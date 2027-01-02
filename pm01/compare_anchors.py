"""Compare frozen action labels at 18k and 20k for two restarts of the same 20k teacher."""

import argparse
import json
from pathlib import Path

from pm01.compare_retention import STEPS, _load_trials, _rank, compare, verify_restart
from pm01.pipeline import read
from pm01.retention_exposure import audit_exposure
from pm01.retention_trial import ANCHORS, trial_inputs, verify_anchor_parent
from pm01.verify_recipe import require
from pm01.verify_teacher_segment import paired_changes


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
