"""Evaluate a single training rise command chosen from the initial pose on a held-out floor panel."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_pose_transfer import PoseProbe, align_reference
from pm01.floor_prefix_replay import initial_features
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import compare, measured_support, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


@torch.inference_mode()
def evaluate(work, study, panel, baseline, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    ck = work / "teacher/last.pt"
    training_path = work / "lying-training-panel.json"
    paired, old = read(study), read(baseline)
    if (
        paired["split"] != "train"
        or paired["panel"] != digest(training_path)
        or paired["teacher"] != digest(ck)
        or old["teacher"] != paired["teacher"]
        or old["split"] != "validation"
        or old["plan"] != digest(panel)
    ):
        raise ValueError("Measured donor and validation inputs must match this teacher")
    training = read(training_path)["motions"]
    donors = {r["key"]: r for r in training if r["key"] in paired["donors"]}
    targets = {r["key"]: r for r in read(panel)["motions"] if r["split"] == "validation"}
    if (
        set(donors) != set(paired["donors"])
        or any(r["split"] != "train" for r in donors.values())
        or {r["sha256"] for r in training} & {r["sha256"] for r in targets.values()}
        or set(targets) != {r["clip"] for r in old["cases"]}
    ):
        raise ValueError("Held-out targets and train-only donors must be distinct")
    cfg = settings()
    actor = load_actor(ck, student=False)
    probe = PoseProbe(cfg)
    nominal = probe.kd.copy()
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    damp = nominal.clip(*drive.joint_override_converter_param.damping_clamp)
    refs = load_floor_references(cfg, list(donors.values()) + list(targets.values()))
    span = np.ptp(probe.m.jnt_range[probe.m.dof_jntid[probe.dq]], axis=1)
    features = {k: initial_features(ref, span) for k, ref in refs.items()}
    choices, cases = {}, []
    for key, target in targets.items():
        allowed = [
            k
            for k, r in donors.items()
            if source_interval(r)[0] != source_interval(target)[0] and r["subject"] != target.get("subject")
        ]
        dist, donor = min((float(np.linalg.norm(features[key] - features[k])), k) for k in allowed)
        choices[key] = dict(donor=donor, distance=dist)
        command, _ = align_reference(refs[donor], refs[key])
        boundary = len(command["future"])
        command = final_pose_hold(command)
        probe.reset_ref = refs[key]
        for prev in old["cases"]:
            if prev["clip"] != key:
                continue
            if (
                prev["controller"] != "teacher"
                or prev["start_frame"] != 0
                or prev["delay_ms"] not in (0, 20, 40)
                or prev["damping"] not in ("sdk", "nominal")
            ):
                raise ValueError("Unexpected control trial")
            probe.seed = prev["seed"]
            probe.kd = nominal if prev["damping"] == "nominal" else damp
            data = StandingProbe.init(probe, refs[key])
            exact = np.r_[data.qpos, data.qvel]
            outcome = measure_hold(probe, cfg, StandHandoff(actor, None, boundary), command, prev["delay_ms"])
            np.testing.assert_array_equal(probe.actual_initial, exact)
            cases.append(
                dict(
                    **{
                        k: prev[k]
                        for k in ("clip", "start_frame", "seed", "damping", "delay_ms", "controller")
                    },
                    **outcome,
                )
            )
    result = dict(
        split="validation",
        teacher=digest(ck),
        panel=digest(panel),
        donor_study=digest(study),
        choices=choices,
        cases=cases,
    )
    result["paired"] = compare(result, read(panel), "teacher", old, "teacher")
    result["regional"] = measured_support(result, read(panel), "teacher", training)
    result["original_regional"] = measured_support(old, read(panel), "teacher", training)
    write(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "study", "panel", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
