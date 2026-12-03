"""Train the SONIC decoder in SDK physics with only a short-buffer tracker reference at inference."""

import argparse
import csv
from pathlib import Path

import joblib
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from pm01.bones_retarget import G1_XML, load_csv
from pm01.headset_reference import ReferenceFit, features, head_yaw, load, tracker_recording
from pm01.paths import CONFIG, digest, read, write
from pm01.sdk_training import Episode, train


class TrackerEpisode(Episode):
    def obs(self):
        observed = super().obs()
        self.paired_reference_token = observed["tokenizer"]
        prop = observed["actor_obs"]
        return ReferenceFit.command(
            torch.from_numpy(self.ref["tracker_prediction"][self.t]),
            self.ref["tracker_yaw"][self.t],
            self.data.xquat[self.sdk.base],
            prop,
            lambda observation: observation,
        )

    def tracking_reward(self, errors):
        # Penalize both arm errors in the same aligned coordinates as tracker_support_panel.
        ref = self.ref
        base = self.sdk.base
        rr = Rotation.from_quat(ref["root_quat_w"][self.t], scalar_first=True)
        qr = Rotation.from_quat(self.data.xquat[base], scalar_first=True)

        # The evaluation obtains the relative heading from the first matrix columns.
        def heading(r):
            matrix = r.as_matrix()
            return np.arctan2(matrix[1, 0], matrix[0, 0])

        yaw = Rotation.from_euler("z", heading(qr) - heading(rr))
        target = ref["body_pos_w"][self.t, self.sdk.ee_ref[2:]] - ref["root_pos_w"][self.t]
        observed = self.data.xpos[self.sdk.ee[2:]] - self.data.xpos[base]
        arm_mse = np.square(observed - yaw.apply(target)).sum(-1).mean()
        return super().tracking_reward(errors) + float(np.exp(-arm_mse / 0.01))


def attach_predictions(refs, predictions):
    if set(refs) != set(predictions):
        raise ValueError("Tracker inputs and reward motions differ")
    for key, ref in refs.items():
        pose, yaw = predictions[key]
        n = len(ref["dof_pos"])
        if (
            pose.shape != (len(yaw), 630)
            or abs(len(yaw) - n) > 2
            or not np.isfinite(pose).all()
            or not np.isfinite(yaw).all()
            or not len(yaw)
        ):
            raise ValueError("Incomplete tracker frames for " + key)
        ix = np.minimum(np.arange(n), len(yaw) - 1)
        ref.update(tracker_prediction=pose[ix], tracker_yaw=yaw[ix])


def run(a):
    torch.set_num_threads(2)
    parent = load(a.tracker)
    if parent.offsets[-1] != 3:
        raise ValueError("A 60 ms tracker is required")
    slots = read(a.pairs_manifest)
    if digest(a.library) != slots["source_sha256"] or slots["held_hash_overlap"] != 0:
        raise ValueError("Training motion registry mismatch")
    with (CONFIG / "motions.tsv").open() as stream:
        catalog = list(csv.DictReader(stream, delimiter="\t"))
    held = set(slots["held_subjects"])
    forbidden = {r["sha256"] for r in catalog if r["split"] != "train" or r["subject"] in held}
    allowed = set(slots["keys"])
    rows = [
        r
        for r in catalog
        if r["split"] == "train"
        and r["key"] in allowed
        and r["subject"] not in held
        and r["sha256"] not in forbidden
        and r["source"].endswith(".csv")
        and int(r["start_frame"]) == 0
    ]
    indices = np.random.default_rng(347901).choice(len(rows), a.clips, replace=False)
    rows = [rows[i] for i in indices]
    data = joblib.load(a.library, mmap_mode="r")
    chosen = {r["key"]: data[r["key"]] for r in rows}
    extra_files = {}
    if a.activities:
        selection = read(a.activities.parent / "selection.json")
        additions = read(a.activities)
        if additions["plan_sha256"] != digest(a.activities.parent / "selection.json") or selection[
            "pairs_manifest"
        ] != digest(a.pairs_manifest):
            raise ValueError("Activity conversion and tracker training manifests differ")
        approved = {r["key"]: r for r in selection["selected"]}
        used_hashes = {r["sha256"] for r in catalog}
        for r in additions["records"]:
            key = r["key"]
            base = approved[key]
            if (
                any(r[k] != v for k, v in base.items())
                or r["split"] != "train"
                or r["subject"] in held
                or r["subject"] in selection["excluded_people"]
                or r["sha256"] in used_hashes
                or key in chosen
            ):
                raise ValueError(f"Duplicate or unapproved activity {key}")
            cache = a.activities.parent / "converted"
            receipt = read(cache / (key + ".json"))
            path = cache / (key + ".pkl")
            if (
                not receipt["quality"]["accepted"]
                or receipt["input"] != base
                or receipt["frames"] != r["frames"]
                or digest(path) != receipt["output_sha256"]
                or receipt["output_sha256"] != r["output_sha256"]
            ):
                raise ValueError(f"Changed or unverified activity motion {key}")
            chosen[key] = joblib.load(path)
            used_hashes.add(r["sha256"])
            extra_files[key] = r["frames"]
            rows.append(r)
    stage = a.output
    stage.mkdir(exist_ok=True, parents=True)
    recipe = dict(
        policy=digest(a.policy),
        tracker=digest(a.tracker),
        pairs=digest(a.pairs_manifest),
        keys=[r["key"] for r in rows],
        training_people=sorted({r["subject"] for r in rows}),
        sensor_frames_per_second=50,
        preview_frames=3,
        cumulative_updates=a.steps,
        envs=a.envs,
        method="Frozen tracker and SONIC robot encoder; final decoder layer, critic, 24-step PPO. "
        "Reward uses paired motion; only inferred reference, actual base attitude and proprioception "
        "reach the policy. Standing, partial-motion resets, actual 0/20/40 ms delays and both damping settings.",
        validation="Rank fixed checkpoints by development completion then survival. Advance to other "
        "people only on an improved development result. Require improvements in both other person groups "
        "and no deterioration of common-frame arm tracking before extending the mode-specific decoder.",
        sealed_test_used=False,
    )
    if a.activities:
        recipe["activities_sha256"] = digest(a.activities)
    if a.reference_action_teacher:
        recipe["action_teacher"] = "Frozen parent on the same robot state with the recorded reference"
    if (stage / "protocol.json").exists() and read(stage / "protocol.json") != recipe:
        raise ValueError("Use a different directory for a different trial")
    write(stage / "protocol.json", recipe)
    bank = stage / "training.pkl"
    if not bank.exists():
        tmp = bank.with_suffix(".tmp")
        joblib.dump(chosen, tmp)
        tmp.rename(bank)
    g1 = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [g1.joint(i).name for i in range(1, g1.njnt)]
    prediction = {}
    with torch.inference_mode():
        for r in rows:
            path = a.bones / r["source"]
            if digest(path) != r["sha256"]:
                raise ValueError("Changed tracker training recording " + r["key"])
            q = load_csv(path, names)[0]
            if r["key"] in extra_files:
                q = q[: extra_files[r["key"]]]
            n = min(len(q), len(chosen[r["key"]]["dof"]))
            if abs(n - len(q)) > 2 or abs(n - len(chosen[r["key"]]["dof"])) > 2:
                raise ValueError("Tracking clock and paired motion differ")
            xyz, rot = tracker_recording(q[:n], g1, ankles=parent.ankles)
            x = torch.from_numpy(features(xyz, rot, parent.offsets))
            prediction[r["key"]] = torch.cat([parent(v) for v in x.split(256)]).numpy(), head_yaw(rot[:, 2])
    scores = sorted({max(1, a.steps // 4), max(1, a.steps // 2), a.steps})
    train(
        "tracker",
        a.steps,
        a.envs,
        stage,
        "pm01-tracker-physical-ppo",
        a.project,
        not a.no_wandb,
        347902,
        scores[0],
        bank=bank,
        weights=dict.fromkeys(chosen, 1.0),
        warmstart=a.policy,
        retain=True,
        tracker_predictions=prediction,
        keep_steps=scores,
        reference_action_teacher=a.reference_action_teacher,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("policy", "tracker", "pairs-manifest", "bones", "library", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--activities", type=Path, help="Additional verified paired training clips from prepare_tracker_activities"
    )
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--clips", type=int, default=128)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument(
        "--reference-action-teacher", action="store_true",
        help="Supervise the decoder with actions of the frozen parent on the paired reference during training",
    )
    a = p.parse_args()
    if min(a.steps, a.envs, a.clips) < 1:
        p.error("Expected positive training sizes")
    run(a)
