"""Validate the frozen, cross-person linear get-up command as a physical task in the official SDK."""

import argparse
from pathlib import Path
import re

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_reference_phase import CommandProbe, choose_command, run_case
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def summarize(results):
    people = {}
    recordings = {}
    groups = {}
    gains, losses = [], []
    paired = {(5553311, 0), (5553311, 40), (5553312, 0), (5553312, 40)}
    for key, row in results.items():
        cases = row["checks"]
        person, source = row["subject"], row["source"]
        if len(cases) != 4 or {(c["seed"], c["delay_ms"]) for c in cases} != paired:
            raise ValueError("Expected both paired starts and delays")
        record = recordings.setdefault(source, dict(subject=person, windows=[], robust_windows=[]))
        if record["subject"] != person:
            raise ValueError("A source recording has multiple people")
        record["windows"].append(key)
        people.setdefault(person, set()).add(source)
        new = all(c["linear"]["task_hold"] for c in cases) and not all(c["baseline"]["task_hold"] for c in cases)
        if new:
            gains.append(key)
            record["robust_windows"].append(key)
        group = groups.setdefault(row["group"], {})
        for c in cases:
            if c["baseline"]["task_hold"] and not c["linear"]["task_hold"]:
                losses.append(dict(key=key, seed=c["seed"], delay_ms=c["delay_ms"]))
            stat = group.setdefault(str(c["delay_ms"]), dict(conditions=0, baseline=0, linear=0))
            stat["conditions"] += 1
            for mode in ("baseline", "linear"):
                stat[mode] += int(c[mode]["task_hold"])
    sources = sorted({results[k]["source"] for k in gains})
    subjects = sorted({results[k]["subject"] for k in gains})
    return dict(
        groups=groups,
        recordings=recordings,
        people={p: sorted(v) for p, v in people.items()},
        robust_new_windows=gains,
        robust_new_recordings=sources,
        robust_new_people=subjects,
        lost_cases=losses,
        eligible_for_command_distillation=len(subjects) >= 2 and len(sources) >= 2 and not losses,
    )


def validation_rows(panels, training_rows, manifest, donors):
    trained_sources = {r["source"] for r in manifest["clips"]} | {r["source"] for r in training_rows}
    trained_people = {r["subject"] for r in training_rows} | {p for d in donors.values() for p in d["people"]}
    for item in manifest["clips"]:
        if item.get("subject"):
            trained_people.add(item["subject"])
        bones = re.search(r"__(A[0-9]+)\.csv$", item["source"])
        legacy = re.search(r"_(subject[0-9]+)\.bvh$", item["source"])
        if bones:
            trained_people.add(bones.group(1))
        if legacy:
            trained_people.add("LAFAN_" + legacy.group(1))
    training_hashes = {r["sha256"] for r in training_rows}
    rows = []
    for group, panel in panels.items():
        if panel.get("independent_test_used", False):
            raise ValueError("Expected a development split")
        if group == "exercise" and panel.get("profile") != "floor-exercise-validation":
            raise ValueError("Expected the subject-separated floor exercise profile")
        for source_row in panel["motions"]:
            if source_row["split"] != "validation":
                continue
            row = dict(source_row, group=group)
            if group == "lafan":
                # The legacy manifest contains four windows of one LAFAN recording.
                name, frame = row["key"].rsplit("_floor50_", 1)
                if not frame.isdigit() or name != "fallAndGetUp1_subject4":
                    raise ValueError("Unknown legacy source identity")
                row.update(source=name + ".bvh", subject="LAFAN_subject4", target_support="legacy_floor")
            if (
                row["subject"] in trained_people
                or row["source"] in trained_sources
                or row["sha256"] in training_hashes
            ):
                raise ValueError("Validation overlaps the training people, recordings or reference content")
            rows.append(row)
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate validation window")
    return rows


@torch.inference_mode()
def run(work, training, search, bones, lafan, exercise, output):
    torch.set_num_threads(1)
    train_plan = read(training / "plan.json")
    train_audit = read(training / "audit.json")
    train_partial = read(training / "partial.json")
    verified = read(training / "verified.json")
    gates = train_audit["gates"]
    eligible = {(end, method) for end, g in gates.items() for method, s in g.items() if s["eligible"]}
    if (
        eligible != {("task_hold", "linear")}
        or gates != verified["gates"]
        or train_audit["split"] != "train"
        or train_audit["independent_test_used"]
        or train_audit["plan"] != digest(training / "plan.json")
        or train_partial["plan"] != train_audit["plan"]
        or train_audit["partial"] != digest(training / "partial.json")
        or verified["files"]["audit.json"] != digest(training / "audit.json")
    ):
        raise ValueError("The training gate did not qualify this method and endpoint")
    ck = work / "teacher/update-2400.pt"
    if (
        train_plan["inputs"]["teacher"] != digest(ck)
        or train_plan["inputs"]["bank"] != digest(work / "achieved-panel.json")
        or train_plan["inputs"]["prior"] != digest(search / "audit.json")
        or read(search / "audit.json")["selection"] != digest(search / "selection.json")
    ):
        raise ValueError("Teacher, bank or training selection changed")
    archive_paths = {g: work / f"sdk/{g}-2400.json" for g in ("bones", "lafan")}
    panels = {"bones": bones, "lafan": lafan, "exercise": exercise}
    archives = {}
    for group, p in archive_paths.items():
        a = read(p)
        if a["teacher"] != digest(ck) or a["plan"] != digest(panels[group]) or a["split"] != "validation":
            raise ValueError("Archived SDK controls use another panel or teacher")
        archive = [
            c
            for c in a["cases"]
            if c["controller"] == "teacher"
            and c["start_frame"] == 0
            and c["seed"] == 0
            and c["delay_ms"] == 0
            and c["damping"] == "sdk"
        ]
        archives[group] = {c["clip"]: c for c in archive}
        if len(archive) != len(archives[group]):
            raise ValueError("Ambiguous archived controller")
    donors = train_plan["qualified_donors"]
    bank = [r for r in read(work / "achieved-panel.json")["motions"] if r["key"] in donors]
    if {r["key"] for r in bank} != set(donors) or any(r["split"] != "train" for r in bank):
        raise ValueError("Incomplete frozen bank")
    trained = [
        r
        for name in ("lying-training", "exercise", "achieved")
        for r in read(work / f"{name}-panel.json")["motions"]
    ]
    panel_data = {g: read(p) for g, p in panels.items()}
    rows = validation_rows(panel_data, trained, read(work / "data/manifest.json"), donors)
    for g in archives:
        if set(archives[g]) != {r["key"] for r in rows if r["group"] == g}:
            raise ValueError("Archived native validation coverage changed")
    fitted = read(search / "selection.json")["rows"]
    inputs = dict(
        training=digest(training / "verified.json"),
        bank=digest(work / "achieved-panel.json"),
        teacher=digest(ck),
        panels={g: digest(p) for g, p in panels.items()},
        baseline={g: digest(p) for g, p in archive_paths.items()},
    )
    protocol = dict(
        inputs=inputs,
        targets=[r["key"] for r in rows],
        seeds=train_plan["seeds"],
        delays=train_plan["delays"],
        method="linear",
        endpoint="task_hold",
        qualified_donors=donors,
        independent_test_used=False,
    )
    plan = output / "plan.json"
    if plan.exists() and read(plan) != protocol:
        raise ValueError("Frozen validation inputs changed")
    write(plan, protocol)
    cfg = settings()
    sdk = CommandProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    refs = load_floor_references(cfg, bank + fitted + rows)
    actor = load_actor(ck, student=False)
    reproduced = {}
    for row in fitted:
        k = row["key"]
        old = train_partial["results"][k]
        sel, _, lin, _, scores = choose_command(row, refs, donors, sdk, cfg)
        if (
            sel != old["donor"]
            or lin.tolist() != old["linear_clock"]
            or scores.keys() != old["candidate_scores"].keys()
        ):
            raise ValueError("Training donor selection or its clock did not reproduce")
        np.testing.assert_allclose(
            list(scores.values()), [old["candidate_scores"][key] for key in scores], atol=1e-6, rtol=1e-6
        )
        reproduced[k] = sel
    write(output / "training-replay.json", dict(plan=digest(plan), choices=reproduced))
    results = {}
    for row in rows:
        k = row["key"]
        group = row["group"]
        dest = output / k / "case.json"
        if dest.exists():
            item = read(dest)
            if item["plan"] != digest(plan):
                raise ValueError("Cached result belongs to another frozen plan")
        else:
            native = refs[k]
            n = len(native["future"])
            selected, cmd, clock, _, scores = choose_command(row, refs, donors, sdk, cfg)
            historical = None
            if group in archives:
                old = archives[group][k]
                historical = run_case(sdk, cfg, actor, native, native, np.arange(n), 0, 0)
                if (
                    historical["first_failure"] != old["first_failure"]
                    or historical["survival_s"] != old["survival_s"]
                ):
                    raise ValueError(f"Native SDK control differs for {k}")
            checks = []
            for seed in protocol["seeds"]:
                for ms in protocol["delays"]:
                    base = run_case(sdk, cfg, actor, native, native, np.arange(n), seed, ms)
                    start = sdk.actual_initial.copy()
                    candidate = run_case(sdk, cfg, actor, native, cmd, clock, seed, ms)
                    np.testing.assert_array_equal(start, sdk.actual_initial)
                    checks.append(dict(seed=seed, delay_ms=ms, baseline=base, linear=candidate))
            item = dict(
                key=k,
                subject=row["subject"],
                source=row["source"],
                group=group,
                support=row["target_support"],
                plan=digest(plan),
                donor=selected,
                scores=scores,
                clock=clock.tolist(),
                historical=historical,
                checks=checks,
            )
            write(dest, item)
        results[k] = item
        write(output / "partial.json", dict(plan=digest(plan), results=results))
    write(
        output / "audit.json",
        dict(
            plan=digest(plan),
            partial=digest(output / "partial.json"),
            split="validation",
            outcome=summarize(results),
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "training", "search", "bones", "lafan", "exercise", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    run(**vars(p.parse_args()))
