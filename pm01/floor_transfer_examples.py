"""Capture new physical rise demonstrations from replicated cross-person training commands."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_approach_command import loaded_hold
from pm01.floor_arm_clearance import project
from pm01.floor_command_policy import robust
from pm01.floor_demonstrated_commands import check_examples
from pm01.floor_motor_demonstrations import CaptureCommands, MotorReference
from pm01.floor_physical_references import REPLAY_SEEDS, PoseRecorder
from pm01.floor_pose_transfer import DELAYS, align_reference
from pm01.floor_prefix_replay import initial_features
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.multimotion_audit import MotionAudit
from pm01.native_references import convert
from pm01.paths import SDK, digest, read, write


@torch.inference_mode()
def run(work, matrix, capture, motor_audit, output):
    torch.set_num_threads(1)
    if (output / "audit.json").exists():
        raise FileExistsError(output)
    lib, _ = check_examples(work, capture, motor_audit)
    data = read(matrix)
    checkpoint = work / "teacher/last.pt"
    panel = work / "lying-training-panel.json"
    if (
        data["inputs"]["teacher"] != digest(checkpoint)
        or data["inputs"]["panel"] != digest(panel)
        or data["inputs"]["capture"] != digest(capture)
        or data["inputs"]["motor_audit"] != digest(motor_audit)
        or data["split"] != "train"
        or data["independent_test_used"]
    ):
        raise ValueError("The teacher and the audited training bank must match")
    library = {r["key"]: r for r in lib}
    target_rows = {r["key"]: r for r in read(panel)["motions"]}
    people = {r[f] for r in lib for f in ("subject", "donor_subject")}
    sources = {r[f] for r in lib for f in ("source", "donor_source")}
    selected = {}
    for item in data["records"]:
        key = item["key"]
        r = target_rows[key]
        if (
            r["split"] != "train"
            or r["subject"] in people
            or r["source"] in sources
            or r["source"] != item["source"]
        ):
            raise ValueError("Unexpected demonstration person or recording in the recipient cohort")
        valid = [k for k, cs in item["scans"].items() if robust(cs)]
        if valid and not robust([z["original"] for z in item["routes"]]):
            selected[key] = (valid, item)
    if not selected:
        raise ValueError("No additional physical witness")
    cfg = settings()
    probe = PoseRecorder(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    probe.kd = probe.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    span = np.ptp(probe.m.jnt_range[probe.m.dof_jntid[probe.dq]], axis=1)
    actor = load_actor(checkpoint, student=False)
    geometry = MotionAudit(work / "assets")
    refs = load_floor_references(cfg, [target_rows[k] for k in selected] + lib)
    (output / "references").mkdir(parents=True, exist_ok=True)
    (output / "demonstrations").mkdir(exist_ok=True)
    records, reports = {}, {}
    for key, (valid, item) in selected.items():
        row = target_rows[key]
        target = refs[key]
        initial = initial_features(target, span)
        name = min(valid, key=lambda k: (np.linalg.norm(initial - initial_features(refs[k], span)), k))
        command, _ = align_reference(refs[name], target)
        orig = next(c for c in item["scans"][name] if c["seed"] == 0 and c["delay_ms"] == 0)
        probe.seed, probe.reset_ref = 0, target
        boundary = len(command["future"])
        full = final_pose_hold(command)
        physical = measure_hold(probe, cfg, StandHandoff(actor, None, boundary), full, 0)
        if (
            not loaded_hold(physical)
            or physical["survival_s"] != orig["survival_s"]
            or len(probe.poses) != boundary + 101
        ):
            raise ValueError("Cross-person physical realization was not reproduced")
        poses = np.asarray(probe.poses[: boundary + 1])
        motion, projection = convert(poses, probe.m, True, geometry=geometry)
        raw = quality = geometry.check(motion)
        correction = None
        if not raw["accepted"] and "penetration_over_1mm" in raw["rejection_reasons"]:
            motion, correction = project(geometry, motion)
            quality = geometry.check(motion)
        out_key = "physical_transfer_" + key
        result = dict(
            key=out_key,
            family="floor",
            split="train",
            target=key,
            donor=name,
            source=row["source"],
            subject=row["subject"],
            donor_subject=library[name]["subject"],
            donor_source=library[name]["source"],
            physical=physical,
            projection=projection,
            raw_geometry=raw,
            geometry=quality,
            arm_correction=correction,
        )
        records[out_key] = result
        if not quality["accepted"]:
            continue
        path = output / "references" / (out_key + ".pkl")
        joblib.dump(motion, path)
        result.update(path=str(path.resolve()), sha256=digest(path))
        achieved = load_floor_references(cfg, [result])[out_key]
        result.update(
            initial_joint_change_rad=float(np.max(np.abs(achieved["dof_pos"][0] - poses[0, probe.q]))),
            initial_height_change_m=float(abs(achieved["root_pos_w"][0, 2] - poses[0, 2])),
        )
        reference = final_pose_hold(achieved)
        end = len(achieved["future"])
        collector = CaptureCommands(actor, boundary, reference)
        probe.seed, probe.reset_ref = 0, target
        driver = measure_hold(probe, cfg, collector, full, 0)
        if not loaded_hold(driver) or driver["survival_s"] != physical["survival_s"]:
            raise ValueError("Action labels changed the physical realization")
        samples = {k: np.stack([s[k] for s in collector.samples]) for k in collector.samples[0]}
        np.testing.assert_allclose(samples["qpos"][: boundary + 1], poses, atol=1e-9, rtol=0)
        offsets = (samples["action"].astype(float) - samples["feedback"]) * probe.scale
        if len(reference["future"]) - len(offsets) not in (0, 1):
            raise ValueError("Misaligned 50 Hz action labels")
        file = output / "demonstrations" / (out_key + ".npz")
        np.savez_compressed(file, **samples, joint_names=probe.names, offset_rad=offsets)
        probe.reset_ref = None
        cases = []
        original = []
        for seed in REPLAY_SEEDS:
            probe.seed = seed
            for ms in DELAYS:
                baseline = measure_hold(probe, cfg, StandHandoff(actor, None, end), reference, ms)
                controller = MotorReference(actor, end, offsets)
                replay = measure_hold(probe, cfg, controller, reference, ms)
                cases.append(dict(seed=seed, delay_ms=ms, clipped_ticks=controller.clipped_ticks, **replay))
                original.append(dict(seed=seed, delay_ms=ms, **baseline))
        result["cases"] = original
        qualifies = (
            result["initial_joint_change_rad"] <= 0.05
            and result["initial_height_change_m"] <= 0.005
            and all(map(loaded_hold, cases))
        )
        reports[out_key] = dict(
            subject=row["subject"],
            source=row["source"],
            donor_source=result["donor_source"],
            path=str(file.resolve()),
            sha256=digest(file),
            frames=len(offsets),
            cases=cases,
            qualifies=qualifies,
        )
        write(output / "progress.json", dict(records=records, reports=reports))
    proof = output / "capture.json"
    write(
        proof,
        dict(
            inputs=dict(teacher=digest(checkpoint), panel=digest(panel), matrix=digest(matrix)),
            split="train",
            records=records,
            independent_test_used=False,
        ),
    )
    accepted = [k for k, r in reports.items() if r["qualifies"]]
    people = sorted({r["subject"] for k, r in reports.items() if k in accepted})
    if len({reports[k]["source"] for k in accepted}) != len(accepted):
        raise ValueError("Duplicate recording")
    write(
        output / "audit.json",
        dict(
            teacher=digest(checkpoint),
            capture=digest(proof),
            matrix=digest(matrix),
            reports=reports,
            people=people,
            accepted=accepted,
            eligible=len(people) >= 2,
            split="train",
            gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "matrix", "capture", "motor-audit", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
