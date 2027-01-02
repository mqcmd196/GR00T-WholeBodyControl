"""Evaluate trailing two-checkpoint means of direct teachers, with no optimizer or new training."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from pm01.compare_anchors import review_anchors
from pm01.compare_retention import STEPS, _rank, compare
from pm01.pipeline import digest, measurements, read
from pm01.retention_trial import ANCHORS
from pm01.teacher_average import create_average, verify_average
from pm01.teacher_validation import case_key
from pm01.verify_recipe import require
from pm01.verify_teacher_segment import _groups, paired_changes

SERIES = ("control", "walk_delay", *ANCHORS)
LATE = STEPS[1:]


def sources(pipeline, control, walk_delay, anchors):
    """Recheck the original SDK results before binding the trajectory of each mean."""
    raw = review_anchors(pipeline, control, walk_delay, anchors)
    folders = dict(control=control, walk_delay=walk_delay, **{a: anchors / a for a in ANCHORS})
    originals = {k: read(pipeline / f"reports/teacher/sdk-{k}.json") for k in (12000, 18000, *STEPS)}
    inputs, reports = {}, {}
    for arm, folder in folders.items():
        inputs[arm], reports[arm] = {}, {}
        for step in STEPS:
            inherited = arm in ANCHORS and step == STEPS[0]
            report = read((walk_delay if inherited else folder) / f"sdk-{step}.json")
            weight = folder / ("initial.pt" if inherited else f"update-{step}.pt")
            require(digest(weight) == report["teacher_sha256"], "Changed source teacher")
            inputs[arm][step] = weight
            reports[arm][step] = report
    return inputs, originals, reports, raw["eligible"]


def build_weights(output, inputs, reports, *, verify):
    """Never average across restarts. The second mean uses the raw 22k source."""
    operation = verify_average if verify else create_average
    receipts = {}
    for arm in SERIES:
        folder = output / arm
        if not verify:
            folder.mkdir()
        receipts[arm] = {}
        for step in LATE:
            previous = step - 2000
            receipts[arm][str(step)] = operation(
                inputs[arm][previous],
                inputs[arm][step],
                folder / f"policy-{step}.pt",
                step=step,
                before_sha=reports[arm][previous]["teacher_sha256"],
                after_sha=reports[arm][step]["teacher_sha256"],
            )
    return receipts


def changes(clips, before, after):
    """Pair both sprint windows and LAFAN walks separately from the broader daily total."""
    a, b = ({case_key(r): r["completed"] for r in report["cases"]} for report in (before, after))
    require(len(a) == len(before["cases"]) == len(after["cases"]) and a.keys() == b.keys(), "Unpaired cases")
    partition = _groups(clips, before["cases"])
    walks = sorted(case_key(r) for r in partition["LAFAN_walk"])
    sprints = sorted(case_key(r) for r in partition["LAFAN_other"] if r["clip"].startswith("sprint"))
    groups = {}
    for label, keys, size in (
        ("walk", walks, 96),
        ("walk40", [k for k in walks if k[3] == 40], 32),
        ("sprint_rep0", [k for k in sprints if k[0].endswith("_rep0")], 6),
        ("sprint_rep1", [k for k in sprints if k[0].endswith("_rep1")], 6),
    ):
        require(len(keys) == size, "Unexpected validation recordings")
        groups[label] = dict(
            before=sum(a[k] for k in keys),
            after=sum(b[k] for k in keys),
            gained=[k for k in keys if b[k] and not a[k]],
            lost=[k for k in keys if a[k] and not b[k]],
        )
    return groups


def summarize(clips, originals, raw, averaged):
    # 20k is inherited in each series. Only the two later reports come from averaged policies.
    series = {a: {20000: raw[a][20000], **averaged[a]} for a in SERIES}
    for arm in SERIES:
        require(set(averaged[arm]) == set(LATE), "Expected only the two late averages")
    metrics = {a: measurements(series[a], "teacher") for a in SERIES}
    comparisons = {}
    for label, reference in (("raw_control", raw["control"]), ("averaged_control", series["control"])):
        pairs = {a: compare(clips, originals, reference, series[a], arm=a) for a in ANCHORS}
        comparisons[label] = dict(results=pairs, eligible=_rank(pairs, ANCHORS))
    effects = {
        a: {
            step: dict(
                paired=paired_changes(clips, raw[a][step], averaged[a][step]),
                motions=changes(clips, raw[a][step], averaged[a][step]),
            )
            for step in LATE
        }
        for a in SERIES
    }
    return dict(
        metrics=metrics,
        comparisons=comparisons,
        within_series=effects,
        late_progress={a: changes(clips, averaged[a][22000], averaged[a][24000]) for a in SERIES},
        eligible=comparisons["raw_control"]["eligible"],
        automatic_promotion=False,
        independent_test_used=False,
        training=False,
    )


def evaluate_one(output, arm, step, workers, project, offline):
    """Reuse only completed SDK files. Refuse to rerun an interrupted trial implicitly."""
    folder = output / arm
    report = folder / f"sdk-{step}.json"
    policy = folder / f"policy-{step}.pt"
    if not report.exists():
        (folder / f"sdk-{step}.started").touch(exist_ok=False)
        command = [
            sys.executable,
            "-B",
            "-m",
            "pm01.teacher_validation",
            "--teacher-only",
            "--checkpoint",
            str(policy),
            "--work",
            str(output / "view"),
            "--workers",
            str(workers),
            "--out",
            str(report),
            "--project",
            project,
        ]
        if offline:
            command.append("--no-wandb")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PM01_WORK=str(output / "view"))
        for name in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_RUN_GROUP"):
            env.pop(name, None)
        with (folder / f"sdk-{step}.log").open("x") as log:
            subprocess.run(command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    return report


def audit_report(path, step, receipt, library):
    row = read(path)
    require(
        row["teacher_sha256"] == receipt["sha256"] and row["library_sha256"] == library,
        "Wrong averaged policy or validation library",
    )
    score = measurements({step: row}, "teacher")[step]
    return row, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pipeline", "control", "walk-delay", "anchors", "out"):
        parser.add_argument("--" + name, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-wandb", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for folder in (args.pipeline, args.control, args.walk_delay, args.anchors):
        require(
            not out.is_relative_to(folder) and not folder.is_relative_to(out),
            "Keep averages separate from source runs",
        )
    require(args.workers > 0, "Expected positive worker count")
    direct = args.pipeline / "direct"
    os.environ["PM01_WORK"] = str(direct)
    inputs, original, raw, prior = sources(args.pipeline, args.control, args.walk_delay, args.anchors)
    recipe = read(direct / "recipe.json")
    project = read(args.control / "continuation.json")["inputs"]["project"]
    view = out / "view"
    planfile = out / "plan.json"
    if not out.exists():
        require(not args.verify_only, "No prepared averages")
        view.mkdir(parents=True)
        for name in ("assets", "data", "prepared.json"):
            (view / name).symlink_to(direct / name)
        group = f"pm01-average-{uuid.uuid4().hex[:12]}"
        with (view / "recipe.json").open("x") as stream:
            json.dump(dict(recipe, group=group), stream)
        receipts = build_weights(out, inputs, raw, verify=False)
        with planfile.open("x") as stream:
            json.dump(
                dict(group=group, project=project, offline=args.no_wandb, raw_eligible=prior, policies=receipts),
                stream,
                indent=2,
            )
    plan = read(planfile)
    require(
        plan["project"] == project and plan["raw_eligible"] == prior and plan["offline"] == args.no_wandb,
        "Changed project, recording mode or raw eligibility",
    )
    require(read(view / "recipe.json") == dict(recipe, group=plan["group"]), "Changed evaluation recipe")
    for name in ("assets", "data", "prepared.json"):
        require((view / name).resolve() == (direct / name).resolve(), "Changed evaluation inputs")
    require(plan["policies"] == build_weights(out, inputs, raw, verify=True), "Changed average provenance")
    if args.prepare_only:
        return
    reports = {a: {} for a in SERIES}
    for step in LATE:
        for a in SERIES:
            require(not (out / "STOP").exists(), "Stopped before the next SDK trial")
            path = out / a / f"sdk-{step}.json"
            if not args.verify_only:
                evaluate_one(out, a, step, args.workers, project, args.no_wandb)
            row, score = audit_report(
                path, step, plan["policies"][a][str(step)], original[18000]["library_sha256"]
            )
            require(args.no_wandb or row.get("wandb"), "Missing W&B report")
            reports[a][step] = row
            print(step, a, score, flush=True)
    clips = read(direct / "data/manifest.json")["clips"]
    result = summarize(clips, original, raw, reports)
    result.update(
        plan_sha256=digest(planfile),
        sdk_sha256={f"{a}/{k}": digest(out / a / f"sdk-{k}.json") for a in SERIES for k in LATE},
    )
    summary = out / "summary.json"
    if args.verify_only or summary.exists():
        require(read(summary) == json.loads(json.dumps(result, allow_nan=False)), "Changed comparison results")
    else:
        with summary.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
