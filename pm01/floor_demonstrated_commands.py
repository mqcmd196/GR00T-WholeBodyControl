"""Test an explicit get-up command using physically reproduced training demonstrations."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_approach_command import loaded_hold
from pm01.floor_donor_preview import PREVIEW_TICKS, choose
from pm01.floor_pose_transfer import DELAYS, SEEDS, PoseProbe, align_reference, measured_training
from pm01.floor_prefix_replay import initial_features
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def training_cohort(rows, measured_keys, examples):
    excluded_people = {r[f] for r in examples for f in ("subject", "donor_subject")}
    excluded_sources = {r[f] for r in examples for f in ("source", "donor_source")}
    targets = {}
    for r in sorted(rows, key=lambda r: (r["source"], r["frames"][0], r["key"])):
        if r["split"] != "train":
            raise ValueError("Only training people may enter the example-collection trial")
        if (
            r["key"] in measured_keys
            and not r["key"].startswith("mirror_")
            and r["subject"] not in excluded_people
            and r["source"] not in excluded_sources
        ):
            targets.setdefault(r["source"], r)
    if not targets:
        raise ValueError("No distinct training sources remain outside the demonstration people")
    return list(targets.values())


def check_examples(work, capture_path, motor_audit_path):
    manifest = read(work / "demonstrations/manifest.json")
    motor, captured = read(motor_audit_path), read(capture_path)
    if (
        manifest["audit"] != digest(motor_audit_path)
        or motor["capture"] != digest(capture_path)
        or motor["teacher"] != manifest["teacher"]
        or motor["split"] != "train"
        or motor["independent_test_used"]
        or not motor["eligible"]
        or not captured["split"] == "train"
        or captured["independent_test_used"]
    ):
        raise ValueError("Expected the training run's audited physical demonstrations")
    panel = work / "demo-panel.json"
    report_path = work / "sdk/physical-demo-final.json"
    audit = read(work / "audit.json")
    report = read(report_path)
    if (
        audit["last"] != digest(work / "teacher/last.pt")
        or report["teacher"] != audit["last"]
        or report["plan"] != digest(panel)
        or report["split"] != "train"
        or digest(report_path) != audit["ordinary_demo_replay"]["final"]["sha256"]
    ):
        raise ValueError("Ordinary feedback proof differs from the trained teacher")
    rows = {r["key"]: r for r in read(panel)["motions"]}
    if set(rows) != set(motor["accepted"]) or set(rows) != {r["key"] for r in manifest["sources"]}:
        raise ValueError("The frozen demonstration library changed")
    from pm01.floor_physical_references import REPLAY_SEEDS

    conditions = {(seed, ms) for seed in REPLAY_SEEDS for ms in (0, 20, 40)}
    examples = []
    for s in manifest["sources"]:
        key = s["key"]
        m, r = captured["records"][key], rows[key]
        cases = [c for c in report["cases"] if c["clip"] == key and c["damping"] == "sdk"]
        if (
            r["sha256"] != m["sha256"]
            or digest(r["path"]) != r["sha256"]
            or s["person"] != m["subject"]
            or s["donor_source"] != m["donor_source"]
            or r["split"] != m["split"]
            or m["split"] != "train"
            or s["source"] != m["source"]
            or not m["geometry"]["accepted"]
            or len(cases) != len(conditions)
            or {(c["seed"], c["delay_ms"]) for c in cases} != conditions
            or not all(c["controller"] == "teacher" and c["switch_tick"] is None and loaded_hold(c) for c in cases)
        ):
            raise ValueError(f"Unverified demonstration or ordinary-feedback hold: {key}")
        examples.append(m)
    return examples, manifest


def run_target(row, target, library, measured, actor, control, probe, cfg, joint_span):
    original_key = row["key"]
    signatures = {k: initial_features(r, joint_span) for k, r in library.items()}
    commands = {}
    starts = {}
    default = final_pose_hold(target)
    for seed in SEEDS:
        probe.seed = seed
        data = StandingProbe.init(probe, target)
        actual = {
            "dof_pos": data.qpos[probe.q][None].copy(),
            "root_quat_w": data.qpos[3:7][None].copy(),
            "root_pos_w": data.qpos[:3][None].copy(),
        }
        state = np.r_[data.qpos, data.qvel]
        if np.any(data.qvel):
            raise ValueError("A physically stationary recipient start is required")
        sig = initial_features(actual, joint_span)
        ordered = sorted(library, key=lambda k: (np.linalg.norm(sig - signatures[k]), k))
        starts[seed] = (state, [original_key, *ordered])
        commands[seed] = {original_key: (default, len(target["future"]))}
        for k in ordered:
            aligned, _ = align_reference(library[k], actual)
            commands[seed][k] = (final_pose_hold(aligned), len(aligned["future"]))
    probe.reset_ref = target
    full = {}

    def execute(key, seed, ms, version):
        ident = (key, seed, ms, version)
        if ident not in full:
            ref, boundary = commands[seed][key]
            probe.seed = seed
            policy = actor if version == "trained" else control
            result = measure_hold(probe, cfg, StandHandoff(policy, None, boundary), ref, ms)
            np.testing.assert_array_equal(probe.actual_initial, starts[seed][0])
            full[ident] = dict(command=key, seed=seed, delay_ms=ms, **result)
        return full[ident]

    routes = []
    for seed in SEEDS:
        state, ordered = starts[seed]
        for ms in DELAYS:
            probe.seed = seed

            def preview(key):
                ref = commands[seed][key][0]
                short = simulate(probe, cfg, actor, ref, ms // 20, steps=PREVIEW_TICKS)
                np.testing.assert_array_equal(state, probe.actual_initial)
                return dict(
                    completed=short["completed"], survival_s=short["survival_s"], failure=short["first_failure"]
                )

            chosen, forecasts = choose(ordered, preview)
            own = execute(original_key, seed, ms, "trained")
            old = measured[seed, ms]
            if any(own[k] != old[k] for k in ("first_failure", "source_recovered", "strict_hold", "survival_s")):
                raise ValueError(f"Original physical replay differs for {original_key}, seed {seed}, {ms} ms")
            chosen_case = execute(chosen, seed, ms, "trained")
            if forecasts[-1]["completed"] and chosen_case["survival_s"] < PREVIEW_TICKS * 0.02:
                raise ValueError("The executed get-up failed before its successful forecast")
            routes.append(
                dict(
                    chosen=chosen,
                    forecasts=forecasts,
                    original=own,
                    executed=chosen_case,
                    control_same_command=execute(chosen, seed, ms, "control"),
                )
            )

    # Offline collection starts only after locking all four executable decisions.
    # Stop a command at its first failed replication; every witness has four full receipts.
    scans = {}
    for key in sorted(library):
        cases = []
        for seed, ms in ((s, d) for s in SEEDS for d in DELAYS):
            c = execute(key, seed, ms, "trained")
            cases.append(c)
            if not loaded_hold(c):
                break
        scans[key] = cases
    return dict(key=original_key, source=row["source"], subject=row["subject"], routes=routes, scans=scans)


def summarize(records):
    gains, losses, people, witnessed = [], [], set(), {}
    by_delay = {ms: {name: 0 for name in ("original", "executed", "control_same_command")} for ms in DELAYS}
    conditions = {(s, ms) for s in SEEDS for ms in DELAYS}
    for r in records:
        routes = r["routes"]
        if (
            len(routes) != len(conditions)
            or {(c["executed"]["seed"], c["executed"]["delay_ms"]) for c in routes} != conditions
        ):
            raise ValueError("Incomplete executable trials")
        for route in routes:
            for name in by_delay[DELAYS[0]]:
                case = route[name]
                by_delay[case["delay_ms"]][name] += int(loaded_hold(case))
        own = all(loaded_hold(c["original"]) for c in routes)
        chosen = all(loaded_hold(c["executed"]) for c in routes)
        if chosen and not own:
            gains.append(r["source"])
            people.add(r["subject"])
        if own and not chosen:
            losses.append(r["source"])
        good = [
            k
            for k, cases in r["scans"].items()
            if len(cases) == len(conditions)
            and {(c["seed"], c["delay_ms"]) for c in cases} == conditions
            and all(map(loaded_hold, cases))
        ]
        if good:
            witnessed[r["key"]] = good
    return dict(
        sources=len(records),
        eligible_for_command_validation=(
            len(people) >= 2 and not losses and all(c["executed"] > c["original"] for c in by_delay.values())
        ),
        robust_gains=gains,
        robust_losses=losses,
        gained_people=sorted(people),
        by_delay=by_delay,
        train_witnesses=witnessed,
    )


@torch.inference_mode()
def run(work, control_work, original_panel, capture, motor_audit, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    examples, manifest = check_examples(work, capture, motor_audit)
    ck = work / "teacher/last.pt"
    parent = control_work / "teacher/last.pt"
    if digest(parent) != manifest["teacher"] or digest(work / "teacher/initial.pt") != digest(
        control_work / "teacher/initial.pt"
    ):
        raise ValueError("The matched direct teacher or its initialization changed")
    train = work / "lying-training-panel.json"
    rows = {r["key"]: r for r in read(train)["motions"]}
    measured = measured_training(work, rows, dict(training=original_panel, exercises=work / "exercise-panel.json"))
    targets = training_cohort(rows.values(), measured.keys(), examples)
    cfg = settings()
    probe = PoseProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    probe.kd = probe.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    span = np.ptp(probe.m.jnt_range[probe.m.dof_jntid[probe.dq]], axis=1)
    refs = load_floor_references(cfg, targets + examples)
    library = {r["key"]: refs[r["key"]] for r in examples}
    actor, control = load_actor(ck, student=False), load_actor(parent, student=False)
    inputs = dict(
        teacher=digest(ck),
        control=digest(parent),
        panel=digest(train),
        capture=digest(capture),
        motor_audit=digest(motor_audit),
        ordinary_sdk=digest(work / "sdk/physical-demo-final.json"),
        original_panel=digest(original_panel),
        implementation=digest(__file__),
    )
    records = []
    partial = output.with_suffix(".partial.json")
    if partial.is_file():
        previous = read(partial)
        records = previous["records"]
        if previous["inputs"] != inputs or [r["key"] for r in records] != [
            r["key"] for r in targets[: len(records)]
        ]:
            raise ValueError("Saved progress belongs to different inputs or targets")
    for row in targets[len(records) :]:
        key = row["key"]
        records.append(run_target(row, refs[key], library, measured[key], actor, control, probe, cfg, span))
        write(partial, dict(inputs=inputs, records=records))
    write(
        output,
        dict(
            inputs=inputs,
            split="train",
            gpu_seconds=0,
            preview_ticks=PREVIEW_TICKS,
            independent_test_used=False,
            records=records,
            summary=summarize(records),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "control-work", "original-panel", "capture", "motor-audit", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
