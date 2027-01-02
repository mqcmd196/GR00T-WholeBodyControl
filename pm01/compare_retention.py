"""Compare two matched restarts without changing the original teacher decision or selecting a student."""

import argparse
import json
from pathlib import Path

from pm01.pipeline import digest, measurements, read, teacher_decision
from pm01.verify_recipe import require
from pm01.verify_teacher_segment import paired_changes

STEPS = (20000, 22000, 24000)


def compare(clips, original, control, retain):
    """Keep the uninterrupted reference separate from the matched restart control."""
    require(set(original) == {12000, 18000, *STEPS}, "Missing original teacher reports")
    require(set(control) == set(retain) == set(STEPS), "Both trials require the same three reports")
    series = {"original": original, "control": control, "retain": retain}
    metrics = {name: measurements(reports, "teacher") for name, reports in series.items()}
    gates = {
        name: teacher_decision({12000: original[12000], 18000: original[18000], 24000: reports[24000]})
        for name, reports in series.items()
    }
    changes = {}
    for step in STEPS:
        changes[step] = {
            "restart_effect": paired_changes(clips, original[step], control[step]),
            "retention_effect": paired_changes(clips, control[step], retain[step]),
            "relative_to_parent": paired_changes(clips, original[18000], retain[step]),
        }
    # The first checkpoint reports the trajectory. Both later measurements count for selection.
    checks = {}
    for metric in ("total", "walk", "daily", "walk40"):
        delta = [metrics["retain"][k][metric] - metrics["control"][k][metric] for k in STEPS[1:]]
        checks[metric] = min(delta) >= 0 and (metric == "walk40" or sum(delta) > 0)
    return dict(
        metrics=metrics,
        paired=changes,
        teacher_gates=gates,
        retention_checks=checks,
        supports_followup=gates["retain"]["continue_teacher"] and all(checks.values()),
        automatic_promotion=False,
        independent_test_used=False,
    )


def review(pipeline, control, retain):
    work = pipeline / "direct"
    prepared = read(work / "prepared.json")
    for file in ("data/validation.pkl", "data/manifest.json"):
        require(digest(work / file) == prepared[file], "Changed original validation inputs")
    clips = read(work / "data/manifest.json")["clips"]

    def report(folder, step, weights):
        row = read(folder / f"sdk-{step}.json")
        require(row["teacher_sha256"] == digest(weights / f"update-{step}.pt"), "Changed teacher weights")
        require(row["library_sha256"] == prepared["data/validation.pkl"], "Changed validation library")
        return row

    original = {k: report(pipeline / "reports/teacher", k, work / "teacher") for k in (12000, 18000, *STEPS)}
    runs = []
    for folder, coefficient in ((control, 0.0), (retain, 0.1)):
        spec = read(folder / "continuation.json")["inputs"]
        require(
            spec["parent_updates"] == 18000
            and spec["target"] == 24000
            and spec["retention_weight"] == coefficient
            and digest(folder / "initial.pt") == original[18000]["teacher_sha256"] == spec["parent"],
            "Unmatched restart",
        )
        require(
            read(folder / "complete.json")["updates"] == 24000
            and digest(folder / "last.pt") == digest(folder / "update-24000.pt"),
            "Incomplete teacher trial",
        )
        runs.append({k: report(folder, k, folder) for k in STEPS})
    return compare(clips, original, *runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pipeline", "control", "retain", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    result = review(args.pipeline, args.control, args.retain)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ("teacher_gates", "retention_checks", "supports_followup")}))


if __name__ == "__main__":
    main()
