"""Compare frozen action labels at 18k and 20k for two restarts of the same 20k teacher."""

import argparse
import json
import math
from pathlib import Path

from pm01.compare_retention import STEPS, _load_trials, _rank, compare, verify_restart
from pm01.pipeline import read
from pm01.retention_exposure import audit_exposure
from pm01.retention_trial import ANCHORS, trial_inputs, verify_anchor_parent
from pm01.teacher_validation import case_key
from pm01.verify_recipe import require
from pm01.verify_teacher_segment import _groups, paired_changes


def _failure(row):
    """Keep the SDK clock, including the standing prefix, and all simultaneous first exits."""
    duration = row["survival_s"]
    require(
        math.isfinite(duration)
        and duration > 0
        and math.isclose(50 * duration, round(50 * duration), abs_tol=1e-8)
        and "first_failure" in row
        and row["completed"] == (row["first_failure"] is None),
        "Inconsistent SDK termination",
    )
    if row["completed"]:
        return None
    failure = row["first_failure"]
    reasons = failure.get("reasons") if isinstance(failure, dict) else None
    require(
        isinstance(reasons, list)
        and reasons
        and all(r in ("anchor_pos", "anchor_ori_full", "ee_body_pos", "foot_pos_xyz") for r in reasons)
        and len(set(reasons)) == len(reasons),
        "Invalid first SDK exit reasons",
    )
    return dict(survival_s=duration, reasons=reasons)


def motion_changes(clips, original, runs):
    """Describe paired walking and sprint changes without adding a selection criterion.

    Case IDs index case_keys. For gains, look up the failed baseline by ID in failures.
    For losses, look up the candidate. Each measured exit is stored once across comparisons.
    """
    common = runs["walk_delay"][20000]
    groups = _groups(clips, common["cases"])
    walk = {case_key(r) for r in groups["LAFAN_walk"]}
    sprint = {case_key(r) for r in groups["LAFAN_other"] if r["clip"].startswith("sprint")}
    keys = sorted(walk | sprint)
    panels = {
        "walk": walk,
        "walk40": {k for k in walk if k[3] == 40},
        "sprint": sprint,
        "sprint_rep0": {k for k in sprint if k[0].endswith("_rep0")},
        "sprint_rep1": {k for k in sprint if k[0].endswith("_rep1")},
    }
    expected = dict(walk=96, walk40=32, sprint=12, sprint_rep0=6, sprint_rep1=6)
    require({k: len(v) for k, v in panels.items()} == expected, "Unexpected walking or sprint panel")
    ids = {name: {i for i, k in enumerate(keys) if k in panel} for name, panel in panels.items()}
    reports = {"walk_delay@20000": common}
    for name, series in {"original": original, **runs}.items():
        for step in STEPS[1:]:
            reports[f"{name}@{step}"] = series[step]
    failures = {}
    for label, report in reports.items():
        require(
            report["independent_test_used"] is False
            and report["library_sha256"] == common["library_sha256"]
            and set(report["scores"]) == {"teacher"}
            and report["student_evaluation_sha256"] is None,
            "Expected matching teacher validation reports",
        )
        rows = {case_key(r): r for r in report["cases"]}
        require(len(rows) == len(report["cases"]) and rows.keys() >= walk | sprint, "Unpaired SDK cases")
        failures[label] = {i: f for i, k in enumerate(keys) if (f := _failure(rows[k])) is not None}

    def pair(baseline, candidate):
        counts = {}
        for name, panel in ids.items():
            before = panel - failures[baseline].keys()
            after = panel - failures[candidate].keys()
            counts[name] = dict(
                cases=len(panel),
                before=len(before),
                after=len(after),
                gained=len(after - before),
                lost=len(before - after),
                gained_ids=sorted(after - before),
                lost_ids=sorted(before - after),
            )
        return dict(baseline=baseline, candidate=candidate, groups=counts)

    def at_steps(reference, arm):
        return {
            step: pair("walk_delay@20000" if reference == "common20" else f"{reference}@{step}", f"{arm}@{step}")
            for step in STEPS[1:]
        }

    return dict(
        case_keys=keys,
        failures=failures,
        matched_label_effect=at_steps("anchor18", "anchor20"),
        relative_to={
            reference: {arm: at_steps(reference, arm) for arm in ANCHORS}
            for reference in ("control", "original", "walk_delay", "common20")
        },
        late_progress={arm: pair(f"{arm}@22000", f"{arm}@24000") for arm in ANCHORS},
    )


def review_anchors(pipeline, control, walk_delay, anchors):
    """Use raw SDK cases. The inherited 20k report is descriptive only."""
    clips, original, runs, _ = _load_trials(pipeline, control, {"walk_delay": walk_delay})
    project = read(control / "continuation.json")["inputs"]["project"]
    parent = verify_anchor_parent(pipeline, walk_delay, project)
    first = runs["walk_delay"][20000]
    require(first["teacher_sha256"] == parent["parent"], "Changed common starting policy")
    results, exposure = {}, {}
    for arm in ANCHORS:
        folder = anchors / arm
        inputs = trial_inputs(parent, arm, 24000, project)
        hashes = verify_restart(folder, inputs)
        rows = {20000: first}
        for step in STEPS[1:]:
            row = read(folder / f"sdk-{step}.json")
            require(row["teacher_sha256"] == hashes[str(step)], f"Different teacher at {step}")
            rows[step] = row
        runs[arm] = rows
        exposure[arm] = audit_exposure(folder, arm, parent["parent"], anchor_sha=inputs["anchor"])
        results[arm] = compare(clips, original, runs["control"], rows, arm=arm)
    matched = {step: paired_changes(clips, runs["anchor18"][step], runs["anchor20"][step]) for step in STEPS[1:]}
    uninterrupted = {
        arm: {step: paired_changes(clips, runs["walk_delay"][step], runs[arm][step]) for step in STEPS[1:]}
        for arm in ANCHORS
    }
    eligible = _rank(results, ANCHORS)
    return dict(
        parent=parent["parent"],
        inherited_updates=20000,
        comparison=results,
        matched_label_effect=matched,
        relative_to_walk_delay=uninterrupted,
        motion_changes=motion_changes(clips, original, runs),
        exposure=exposure,
        eligible=eligible,
        candidate=eligible[0] if eligible else None,
        automatic_promotion=False,
        independent_test_used=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pipeline", "control", "walk-delay", "anchors", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = review_anchors(args.pipeline, args.control, args.walk_delay, args.anchors)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ("eligible", "candidate", "automatic_promotion")}))


if __name__ == "__main__":
    main()
