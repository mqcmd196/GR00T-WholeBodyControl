"""Choose an explicit floor-rise command with a bounded physical preview in SDK simulation."""

import argparse
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_approach_command import approach_reference, summarize
from pm01.floor_pose_transfer import PoseProbe, align_reference
from pm01.floor_prefix_replay import initial_features
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import compare, measured_support, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

PREVIEW_TICKS = 30


def choose(commands, predict):
    """Use the first admissible cross-person command. Keep the default if all forecasts fail."""
    if not commands:
        raise ValueError("An initial command is required")
    predictions = []
    for key in commands:
        forecast = predict(key)
        predictions.append(dict(donor=key, **forecast))
        if forecast["completed"]:
            return key, predictions
    return commands[0], predictions


@torch.inference_mode()
def run(work, study, output, panel=None, baseline=None, training_result=None):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    validation_inputs = (panel, baseline, training_result)
    if any(validation_inputs) and not all(validation_inputs):
        raise ValueError("Validation requires panel, paired control, and qualified training result")
    bank = read(study)
    ck = work / "teacher/last.pt"
    training = work / "lying-training-panel.json"
    if bank["split"] != "train" or bank["teacher"] != digest(ck) or bank["panel"] != digest(training):
        raise ValueError("Training donor bank and teacher must match")
    training_rows = read(training)["motions"]
    if any(r["split"] != "train" for r in training_rows):
        raise ValueError("Only training motions may supply a rise command")
    donors = {r["key"]: r for r in training_rows if r["key"] in bank["donors"]}
    if set(donors) != set(bank["donors"]):
        raise ValueError("Incomplete donor bank")
    if panel:
        accepted, old = read(training_result), read(baseline)
        if (
            not accepted["summary"]["eligible_for_validation"]
            or accepted["study"] != digest(study)
            or accepted["preview_ticks"] != PREVIEW_TICKS
            or accepted["implementation"] != digest(__file__)
            or old["panel"] != digest(panel)
            or old["teacher"] != bank["teacher"]
            or old["donor_study"] != digest(study)
            or old["split"] != "validation"
        ):
            raise ValueError("Frozen training gate and validation comparison must match")
        targets = {r["key"]: r for r in read(panel)["motions"] if r["split"] == "validation"}
        if any(t["sha256"] in {r["sha256"] for r in training_rows} for t in targets.values()):
            raise ValueError("Validation motion occurs in the training inputs")
        controls = {k: (old["choices"][k]["donor"], [c for c in old["cases"] if c["clip"] == k]) for k in targets}
        if {c["clip"] for c in old["cases"]} != targets.keys():
            raise ValueError("Validation comparison has different starts")
    else:
        pairs = bank["pairs"]
        keys = {p["target"] for p in pairs}
        targets = {r["key"]: r for r in training_rows if r["key"] in keys}
        if len(targets) != len(pairs) or len({p["target_source"] for p in pairs}) != len(pairs):
            raise ValueError("Expected distinct, complete training recordings")
        controls = {}
        for p in pairs:
            (full_start,) = (v["cases"] for v in p["variants"] if v["fraction"] == 1)
            controls[p["target"]] = p["donor"], full_start
    cfg = settings()
    probe = PoseProbe(cfg)
    nominal = probe.kd.copy()
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk_kd = nominal.clip(*drive.joint_override_converter_param.damping_clamp)
    joint_range = np.ptp(probe.m.jnt_range[probe.m.dof_jntid[probe.dq]], axis=1)
    refs = load_floor_references(cfg, list((donors | targets).values()))
    features = {k: initial_features(ref, joint_range) for k, ref in refs.items()}
    teacher = load_actor(ck, student=False)
    result = dict(
        split="validation" if panel else "train",
        study=digest(study),
        teacher=digest(ck),
        panel=digest(panel or training),
        implementation=digest(__file__),
        preview_ticks=PREVIEW_TICKS,
        gpu_seconds=0,
        independent_test_used=False,
        pairs=[],
    )
    for key, target in sorted(targets.items()):
        nearest, previous = controls[key]
        available = sorted(
            (float(np.linalg.norm(features[key] - features[k])), k)
            for k, r in donors.items()
            if source_interval(r)[0] != source_interval(target)[0] and r["subject"] != target.get("subject")
        )
        if not previous or not available or nearest != available[0][1]:
            raise ValueError("Closest training command differs from the paired control")
        ordered = [k for _, k in available]
        commands = {k: final_pose_hold(align_reference(refs[k], refs[key])[0]) for k in ordered}
        bridge, geometry = approach_reference(
            probe,
            cfg.manager_env.commands.motion.body_names,
            refs[key],
            align_reference(refs[nearest], refs[key])[0],
        )
        boundaries = {k: len(refs[k]["future"]) for k in ordered}
        if bridge is not None:
            ordered.append("approach")
            commands["approach"] = final_pose_hold(bridge)
            boundaries["approach"] = len(bridge["future"])
        probe.reset_ref = refs[key]
        record = dict(
            target=key,
            source=source_interval(target)[0],
            subject=target.get("subject"),
            default=nearest,
            geometry=geometry,
            abrupt=previous,
            planned=[],
        )
        for c in previous:
            probe.seed = c["seed"]
            ms = c["delay_ms"]
            probe.kd = nominal if c.get("damping", "sdk") == "nominal" else sdk_kd
            physical = StandingProbe.init(probe, refs[key])
            state = np.r_[physical.qpos, physical.qvel]

            def predict(donor):
                started = time.perf_counter()
                sim = simulate(probe, cfg, teacher, commands[donor], ms // 20, steps=PREVIEW_TICKS)
                np.testing.assert_array_equal(state, probe.actual_initial)
                return dict(
                    completed=sim["completed"],
                    survival_s=sim["survival_s"],
                    wall_s=time.perf_counter() - started,
                    failure=sim["first_failure"],
                )

            selected, predictions = choose(ordered, predict)
            default_ok = c["first_failure"] is None or c["survival_s"] > PREVIEW_TICKS * 0.02
            if predictions[0]["completed"] != default_ok:
                raise ValueError("The preview differs from the start of the archived full rollout")
            metrics = measure_hold(
                probe, cfg, StandHandoff(teacher, None, boundaries[selected]), commands[selected], ms
            )
            np.testing.assert_array_equal(state, probe.actual_initial)
            scores = ("source_recovered", "strict_hold", "survival_s")
            if selected == nearest and any(metrics[f] != c[f] for f in scores):
                raise ValueError("The executed default command differs from the control")
            if selected != nearest and metrics["survival_s"] < PREVIEW_TICKS * 0.02:
                raise ValueError("Executed command ended before its successful preview")
            identity = {f: c[f] for f in ("clip", "start_frame", "damping", "controller") if f in c}
            record["planned"].append(
                dict(**identity, seed=probe.seed, delay_ms=ms, chosen=selected, predictions=predictions, **metrics)
            )
        result["pairs"].append(record)
        write(output.with_suffix(".partial.json"), result)
    if panel:
        result["cases"] = [c for r in result["pairs"] for c in r["planned"]]
        result["paired"] = compare(result, read(panel), "teacher", old, "teacher")
        result["regional"] = measured_support(result, read(panel), "teacher", training_rows)
    else:
        counts = summarize(result["pairs"], candidate="planned")
        counts["eligible_for_validation"] = (
            counts["eligible_for_validation"]
            and not counts["lost_four_condition_sources"]
            and all(v["planned"] > v["abrupt"] for v in counts["loaded_holds_by_delay"].values())
        )
        result["summary"] = counts
    write(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "study", "output", "panel", "baseline", "training-result"):
        p.add_argument("--" + arg, type=Path, required=arg in ("work", "study", "output"))
    run(**vars(p.parse_args()))
