"""Capture and replay successful cross-person SDK rises as standalone robot references."""

import argparse
from pathlib import Path
import tempfile

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import build_references, settings
from pm01.floor_approach_command import approach_reference, loaded_hold
from pm01.floor_pose_transfer import DELAYS, SEEDS, PoseProbe, align_reference
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.multimotion_audit import MotionAudit
from pm01.native_references import convert
from pm01.paths import SDK, digest, read, write

REPLAY_SEEDS = (552521, 552522)


class PoseRecorder(PoseProbe):
    def init(self, ref):
        data = super().init(ref)
        self.poses = [data.qpos.copy()]
        return data

    def errors(self, data, ref, t):
        self.poses.append(data.qpos.copy())
        return super().errors(data, ref, t)


def select(pairs):
    chosen = {}
    expected = {(s, d) for s in SEEDS for d in DELAYS}
    for p in pairs:
        if p["source"] in chosen:
            raise ValueError("Duplicate recipient recording")
        for command in ("abrupt", "approach"):
            cases = p[command]
            if len(cases) != len(expected) or {(c["seed"], c["delay_ms"]) for c in cases} != expected:
                raise ValueError("Unpaired training starts")
            if all(loaded_hold(c) for c in cases):
                chosen[p["source"]] = (p, command)
                break
    return chosen


@torch.inference_mode()
def run(work, study, approach, output, repair_control=None):
    torch.set_num_threads(1)
    if (output / "audit.json").exists():
        raise FileExistsError(output)
    bank, sample = read(study), read(approach)
    ck = work / "teacher/last.pt"
    panel = work / "lying-training-panel.json"
    inputs = dict(study=digest(study), approach=digest(approach), teacher=digest(ck), panel=digest(panel))
    if (
        sample["study"] != inputs["study"]
        or bank["split"] != "train"
        or sample["split"] != "train"
        or any(bank[name] != inputs[name] or sample[name] != inputs[name] for name in ("teacher", "panel"))
    ):
        raise ValueError("Source measurements and physical teacher must match")
    control = read(repair_control) if repair_control else None
    if control and (control["inputs"] != inputs or control["eligible"]):
        raise ValueError("The arm correction requires the matched original negative geometry control")
    chosen = select(sample["pairs"])
    rows = {r["key"]: r for r in read(panel)["motions"]}
    keys = {p[k] for p, _ in chosen.values() for k in ("target", "donor")}
    if not keys or any(rows[k]["split"] != "train" for k in keys):
        raise ValueError("Expected verified training-only source recordings")

    cfg = settings()
    sdk = PoseRecorder(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    teacher = load_actor(ck, student=False)
    refs = load_floor_references(cfg, [rows[k] for k in sorted(keys)])
    geometry = MotionAudit(work / "assets")
    packed, records = {}, {}
    (output / "references").mkdir(parents=True, exist_ok=True)
    for source in chosen:
        pair, mode = chosen[source]
        t, d = (rows[pair[k]] for k in ("target", "donor"))
        if t["source"] != source or d["source"] == source or d["subject"] == t["subject"]:
            raise ValueError("Donor and recipient must be distinct training sources and people")
        sdk.seed = 0
        sdk.reset_ref = target = refs[t["key"]]
        command, _ = align_reference(refs[d["key"]], target)
        if mode == "approach":
            command, _ = approach_reference(sdk, cfg.manager_env.commands.motion.body_names, target, command)
            if command is None:
                raise ValueError("Previously executed approach now fails geometry screening")
        boundary = len(command["future"])
        physical = measure_hold(sdk, cfg, StandHandoff(teacher, None, boundary), final_pose_hold(command), 0)
        if not loaded_hold(physical) or len(sdk.poses) != boundary + 101:
            raise ValueError("The actual source trajectory must reproduce the physical rise and hold")
        # Include the original reset and every physical tick up to the end of the rise.
        poses = np.asarray(sdk.poses[: boundary + 1])
        motion, projection = convert(poses, sdk.m, True, geometry=geometry)
        quality = geometry.check(motion)
        k = "sdk_getup_" + t["key"]
        repair = {}
        if control:
            from pm01.floor_arm_clearance import project

            previous = control["records"][k]
            if previous["geometry"] != quality or previous["projection"] != projection:
                raise ValueError("Original trajectory conversion differs from the paired control")
            if "penetration_over_1mm" in quality["rejection_reasons"]:
                motion, details = project(geometry, motion)
                repair.update(initial_geometry=quality, arm_projection=details)
                quality = geometry.check(motion)
        records[k] = dict(
            key=k,
            split="train",
            family="floor",
            target=t["key"],
            donor=d["key"],
            source=source,
            subject=t["subject"],
            donor_source=d["source"],
            donor_subject=d["subject"],
            mode=mode,
            physical=physical,
            geometry=quality,
            projection=projection,
            **repair,
            original_dof=poses[0, sdk.q].tolist(),
            original_root_z=float(poses[0, 2]),
            cases=[],
        )
        if quality["accepted"]:
            packed[k] = motion
            path = output / "references" / (k + ".pkl")
            joblib.dump(motion, path)
            records[k].update(path=str(path.resolve()), sha256=digest(path))
        write(output / "capture.partial.json", records)
    accepted = []
    if packed:
        with tempfile.TemporaryDirectory() as tmp:
            replay = build_references(cfg, Path(tmp), packed)
        sdk.reset_ref = None
        for k, ref in replay.items():
            row = records[k]
            pose = dict(
                initial_joint_change_rad=float(np.max(np.abs(ref["dof_pos"][0] - row["original_dof"]))),
                initial_height_change_m=abs(float(ref["root_pos_w"][0, 2]) - row["original_root_z"]),
            )
            row.update(pose)
            full = final_pose_hold(ref)
            for seed in REPLAY_SEEDS:
                sdk.seed = seed
                for ms in DELAYS:
                    c = measure_hold(sdk, cfg, StandHandoff(teacher, None, len(ref["future"])), full, ms)
                    row["cases"].append(dict(seed=seed, delay_ms=ms, **c))
            if (
                pose["initial_joint_change_rad"] <= 0.05
                and pose["initial_height_change_m"] <= 0.005
                and all(loaded_hold(c) for c in row["cases"])
            ):
                accepted.append(k)
            write(output / "replay.partial.json", records)
    people = sorted({records[k]["subject"] for k in accepted})
    write(
        output / "audit.json",
        dict(
            inputs=inputs,
            repair_control=digest(repair_control) if repair_control else None,
            split="train",
            gpu_seconds=0,
            captured=len(records),
            geometry_accepted=len(packed),
            accepted=accepted,
            people=people,
            eligible=len(people) >= 2,
            records=records,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "study", "approach", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--repair-control", type=Path)
    run(**vars(p.parse_args()))
