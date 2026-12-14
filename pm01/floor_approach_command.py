"""Physically approach a demonstrated floor-rise command from the recipient's stationary start."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.direct_teacher_observations import root_trajectory_features
from pm01.evaluate import rot, settings
from pm01.floor_pose_transfer import DELAYS, SEEDS, PoseProbe, align_reference, starting_pose
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

APPROACH_TICKS = 50


def approach_reference(probe, body_names, target, donor):
    """Construct a physically unassisted command. FK operates on a separate scratch robot."""
    bodies = [probe.m.body(name).id for name in body_names]
    data = mujoco.MjData(probe.m)
    frames = {k: [] for k in ("root_pos_w", "root_quat_w", "body_pos_w", "body_quat_w", "dof_pos")}
    max_overlap = 0.0
    for tick in range(APPROACH_TICKS):
        u = tick / APPROACH_TICKS
        fraction = 1.0 - u * u * (3 - 2 * u)
        pose, extra = starting_pose(probe, donor, target, fraction)
        max_overlap = max(extra, max_overlap)
        if extra > 0.001:
            return None, dict(rejected_tick=tick, excess_self_overlap_m=extra)
        data.qpos[:3] = pose["root_pos_w"][0]
        data.qpos[3:7] = pose["root_quat_w"][0]
        data.qpos[probe.q] = pose["dof_pos"][0]
        mujoco.mj_forward(probe.m, data)
        frames["root_pos_w"].append(data.qpos[:3].copy())
        frames["root_quat_w"].append(data.qpos[3:7].copy())
        frames["body_pos_w"].append(data.xpos[bodies].copy())
        frames["body_quat_w"].append(data.xquat[bodies].copy())
        frames["dof_pos"].append(data.qpos[probe.q].copy())
    prefix = {name: np.stack(values) for name, values in frames.items()}
    for pose, velocity in (("dof_pos", "dof_vel"), ("body_pos_w", "body_lin_vel_w")):
        joined = np.concatenate([prefix[pose], donor[pose][:1]])
        prefix[velocity] = np.gradient(joined, 0.02, axis=0)[:-1]
        prefix[velocity][0] = 0
    quats = prefix["body_quat_w"]
    omega = (rot(quats[1:].reshape(-1, 4)) * rot(quats[:-1].reshape(-1, 4)).inv()).as_rotvec()
    prefix["body_ang_vel_w"] = np.concatenate(
        [np.zeros_like(prefix["body_pos_w"][:1]), omega.reshape(len(quats) - 1, len(bodies), 3) / 0.02]
    )
    ref = {k: np.concatenate([p.astype(donor[k].dtype), donor[k]]) for k, p in prefix.items()}
    n = len(ref["dof_pos"])
    future = np.minimum(np.arange(APPROACH_TICKS)[:, None] + 5 * np.arange(10), n - 1)
    ref["future"] = np.concatenate([future, donor["future"] + APPROACH_TICKS])
    features = root_trajectory_features(
        torch.from_numpy(ref["root_pos_w"][future]), torch.from_numpy(ref["root_quat_w"][future])
    )
    ref["root_features"] = np.concatenate([features.flatten(1).numpy(), donor["root_features"]])
    return ref, dict(rejected_tick=None, excess_self_overlap_m=max_overlap)


class ApproachProbe(PoseProbe):
    def init(self, ref):
        self.arrival = None
        return super().init(ref)

    def observations(self, data, ref, t, previous, hist):
        if t == APPROACH_TICKS:
            angular = rot(data.xquat[self.base]) * rot(ref["root_quat_w"][t]).inv()
            self.arrival = dict(
                pelvis_angle_deg=float(np.degrees(angular.magnitude())),
                joint_rms_rad=float(np.sqrt(np.mean((data.qpos[self.q] - ref["dof_pos"][t]) ** 2))),
                root_height_error_m=float(data.xpos[self.base, 2] - ref["root_pos_w"][t, 2]),
                support=sorted(self.m.body(i).name for i in self.floor_bodies(data)),
            )
        return super().observations(data, ref, t, previous, hist)


def loaded_hold(case):
    return bool(case["strict_hold"] and loaded_regions(case))


def summarize(pairs, candidate="approach"):
    by_delay = {ms: {"abrupt": 0, candidate: 0} for ms in DELAYS}
    gains, losses, people = [], [], set()
    conditions = {(seed, ms) for seed in SEEDS for ms in DELAYS}
    for pair in pairs:
        results = {}
        for name in (candidate, "abrupt"):
            cases = pair[name]
            if len(cases) != len(conditions) or {(c["seed"], c["delay_ms"]) for c in cases} != conditions:
                raise ValueError("Expected every paired seed and delay")
            for c in cases:
                by_delay[c["delay_ms"]][name] += int(loaded_hold(c))
            results[name] = all(loaded_hold(c) for c in cases)
        if results[candidate] and not results["abrupt"]:
            gains.append(pair["source"])
            people.add(pair["subject"])
        if results["abrupt"] and not results[candidate]:
            losses.append(pair["source"])
    eligible = (
        len(people) >= 2
        and len(gains) >= len(losses)
        and all(r[candidate] >= r["abrupt"] for r in by_delay.values())
    )
    return dict(
        sources=len(pairs),
        new_four_condition_sources=gains,
        lost_four_condition_sources=losses,
        new_people=sorted(people),
        loaded_holds_by_delay=by_delay,
        eligible_for_validation=eligible,
    )


@torch.inference_mode()
def run(work, study, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    source = read(study)
    checkpoint = work / "teacher/last.pt"
    panel = work / "lying-training-panel.json"
    rows = {r["key"]: r for r in read(panel)["motions"]}
    pairs = source["pairs"]
    if (
        not pairs
        or source["split"] != "train"
        or source["teacher"] != digest(checkpoint)
        or source["panel"] != digest(panel)
        or len({p["target_source"] for p in pairs}) != len(pairs)
        or set(source["seeds"]) != set(SEEDS)
        or set(source["delays_ms"]) != set(DELAYS)
        or any(r["split"] != "train" for r in rows.values())
    ):
        raise ValueError("Expected the paired training study from the same teacher and named references")
    cfg = settings()
    probe = ApproachProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    probe.kd = probe.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    required = {p[k] for p in pairs for k in ("donor", "target")}
    refs = load_floor_references(cfg, [rows[k] for k in sorted(required)])
    model = load_actor(checkpoint, student=False)
    result = dict(
        split="train",
        study=digest(study),
        teacher=digest(checkpoint),
        panel=digest(panel),
        prefix_ticks=APPROACH_TICKS,
        allocated_gpu_seconds=0,
        pairs=[],
    )
    for i, p in enumerate(pairs):
        t, d = (rows[p[k]] for k in ("target", "donor"))
        if (
            t["subject"] == d["subject"]
            or t["source"] == d["source"]
            or t["source"] != p["target_source"]
            or d["key"] not in source["donors"]
        ):
            raise ValueError("Donor must be a witnessed training rise from another source and person")
        target = refs[t["key"]]
        donor, _ = align_reference(refs[d["key"]], target)
        probe.reset_ref = target
        command, geometry = approach_reference(probe, cfg.manager_env.commands.motion.body_names, target, donor)
        (abrupt,) = [v["cases"] for v in p["variants"] if v["fraction"] == 1]
        record = dict(
            target=t["key"],
            donor=d["key"],
            source=t["source"],
            subject=t["subject"],
            geometry=geometry,
            abrupt=abrupt,
            approach=[],
        )
        if i == 0:
            baseline = final_pose_hold(donor)
            for old in abrupt:
                probe.seed = old["seed"]
                outcome = measure_hold(
                    probe, cfg, StandHandoff(model, None, len(donor["future"])), baseline, old["delay_ms"]
                )
                if not all(outcome[k] == old[k] for k in ("strict_hold", "survival_s", "source_recovered")):
                    raise ValueError("Archived abrupt-command control did not reproduce")
        if command is None:
            record["approach"] = abrupt
        else:
            boundary = len(command["future"])
            ref = final_pose_hold(command)
            for seed in SEEDS:
                probe.seed = seed
                exact = StandingProbe.init(probe, target)
                state = np.r_[exact.qpos, exact.qvel]
                for ms in DELAYS:
                    metrics = measure_hold(probe, cfg, StandHandoff(model, None, boundary), ref, ms)
                    np.testing.assert_array_equal(probe.actual_initial, state)
                    record["approach"].append(dict(seed=seed, delay_ms=ms, arrival=probe.arrival, **metrics))
        result["pairs"].append(record)
        write(output.with_suffix(".partial.json"), result)
    result["summary"] = summarize(result["pairs"])
    result["summary"]["fallback"] = sum(p["geometry"]["rejected_tick"] is not None for p in result["pairs"])
    write(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "study", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    run(**vars(parser.parse_args()))
