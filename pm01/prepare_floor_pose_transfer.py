"""Verify neighboring stationary floor starts on new training reset seeds and prepare reset offsets."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings
from pm01.floor_pose_transfer import DELAYS, SEEDS, PoseProbe, align_reference, starting_pose
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def supported(cases, seeds):
    expected = {(s, d) for s in seeds for d in DELAYS}
    if {(c["seed"], c["delay_ms"]) for c in cases} != expected or len(cases) != len(expected):
        return False
    return all(
        c["strict_hold"]
        and c["hold_ticks"] == c["upright_feet_only_ticks"] == 100
        and c["source_recovered"]
        and c["max_drift_m"] <= 0.20
        and loaded_regions(c)
        for c in cases
    )


@torch.inference_mode()
def verify(work, trials, output, seeds):
    torch.set_num_threads(1)
    if output.exists() or len(set(seeds)) != 2 or min(seeds) < 1 or set(seeds).intersection(SEEDS):
        raise ValueError("Use a fresh output and two new training reset seeds")
    checkpoint = work / "teacher/last.pt"
    panel = work / "lying-training-panel.json"
    study = read(trials)
    if study["split"] != "train" or study["teacher"] != digest(checkpoint) or study["panel"] != digest(panel):
        raise ValueError("Training measurements must match the floor references and teacher")
    cfg = settings()
    rows = {r["key"]: r for r in read(panel)["motions"]}
    if any(r["split"] != "train" for r in rows.values()):
        raise ValueError("Unexpected non-training motion")
    refs = load_floor_references(cfg, list(rows.values()))
    teacher = load_actor(checkpoint, student=False)
    probe = PoseProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    probe.kd = probe.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    eligible, retested = [], []
    resets = read(work / "stationary-clearances.json")["targets"]
    for pair in study["pairs"]:
        donor_key, target_key = pair["donor"], pair["target"]
        if rows[donor_key]["subject"] == rows[target_key]["subject"]:
            raise ValueError("Recipient must differ from the donor person")
        source = refs[donor_key]
        target = refs[target_key]
        aligned, _ = align_reference(source, target)
        candidates = [v for v in pair["variants"] if v["fraction"] < 1 and supported(v["cases"], SEEDS)]
        if not candidates or "0" not in resets.get(donor_key, {}):
            continue
        variant = max(candidates, key=lambda r: r["fraction"])
        pose, overlap = starting_pose(probe, aligned, target, variant["fraction"])
        np.testing.assert_allclose(pose["dof_pos"][0], variant["joints"], atol=1e-7)
        np.testing.assert_allclose(pose["root_quat_w"][0], variant["root"], atol=1e-7)
        if overlap > 0.001:
            raise ValueError("Initial self-penetration exceeds the original probe limit")
        delta = pose["dof_pos"][0] - aligned["dof_pos"][0]
        relative = rot(aligned["root_quat_w"][0]).inv() * rot(pose["root_quat_w"][0])
        if max(abs(delta).max(), relative.magnitude()) < 0.025:
            continue
        # Check the orientations and joint angles in the donor's original world frame.
        probe.reset_ref = dict(
            source,
            root_quat_w=(rot(source["root_quat_w"][0]) * relative).as_quat(scalar_first=True)[None],
            dof_pos=pose["dof_pos"][:1],
            root_pos_w=source["root_pos_w"][:1].astype(float).copy(),
        )
        probe.reset_ref["root_pos_w"][0, 2] = pose["root_pos_w"][0, 2]
        full = final_pose_hold(source)
        checks = []
        for s in seeds:
            probe.seed = s
            for ms in DELAYS:
                metric = measure_hold(
                    probe, cfg, StandHandoff(teacher, None, len(source["future"])), full, ms
                )
                checks.append(dict(seed=s, delay_ms=ms, **metric))
        verified = supported(checks, seeds)
        retested.append(
            dict(
                donor=donor_key,
                target=target_key,
                fraction=variant["fraction"],
                supported=verified,
                cases=checks,
            )
        )
        if verified:
            eligible.append(
                dict(
                    donor=donor_key,
                    target=target_key,
                    donor_source=rows[donor_key]["source"],
                    target_source=rows[target_key]["source"],
                    fraction=variant["fraction"],
                    joint_delta=delta.tolist(),
                    local_rotation_wxyz=relative.as_quat(scalar_first=True).tolist(),
                )
            )
    ready = (
        len({p["donor_source"] for p in eligible}) >= 2 and len({p["target_source"] for p in eligible}) >= 2
    )
    write(
        output,
        dict(
            split="train",
            teacher=digest(checkpoint),
            panel=digest(panel),
            trials=digest(trials),
            joint_names=probe.names,
            seeds=seeds,
            checks=retested,
            variants=eligible,
            ready=ready,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "trials", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs=2, default=[394121, 657831])
    verify(**vars(p.parse_args()))
