"""Compare standing starts and complete walking trials on matched standalone SDK reports."""

import argparse
from collections import Counter
import json
from pathlib import Path

from pm01.verify_recipe import require
from pm01.verify_teacher_segment import paired_changes


def passed_entry(row):
    # The SDK scores 150 control ticks. A failure on tick 150 counts as an exit.
    return row["completed"] or row["survival_s"] > 3.0


def _starts(report):
    require(
        report["student_evaluation_sha256"] is None
        and set(report["scores"]) == {"student_candidate"}
        and report["student_candidate_sha256"],
        "Use standalone student reports",
    )
    rows = {}
    for r in report["cases"]:
        require(
            r["completed"] == (r["first_failure"] is None) and r["survival_s"] > 0,
            "Inconsistent SDK termination",
        )
        if r["start"] == "official_stand":
            require(not r["completed"] or r["survival_s"] >= 3.0, "Truncated standing start")
            rows[r["clip"], r["damping"], r["delay_ms"]] = r
    return rows


def compare(clips, control, candidate):
    """Keep the initial standing phase distinct from tracking to the end of each clip."""
    result = paired_changes(clips, control, candidate)
    old, new = _starts(control), _starts(candidate)
    require(old and old.keys() == new.keys(), "Unpaired standing starts")
    sources = {r["key"]: r["source"] for r in clips}

    def counts(keys):
        def delta(success):
            return dict(
                before=sum(success(old[k]) for k in keys),
                after=sum(success(new[k]) for k in keys),
                gained=sum(success(new[k]) and not success(old[k]) for k in keys),
                lost=sum(success(old[k]) and not success(new[k]) for k in keys),
            )

        def exits(tab):
            # More than one termination condition can fire on one tick.
            return dict(
                Counter(
                    reason
                    for k in keys
                    if not passed_entry(tab[k])
                    for reason in tab[k]["first_failure"]["reasons"]
                )
            )

        return dict(
            trials=len(keys),
            entry=delta(passed_entry),
            full=delta(lambda row: row["completed"]),
            early_reasons=[exits(old), exits(new)],
        )

    result["standing"] = {}
    for label, csv in (("BONES", True), ("LAFAN_walk", False)):
        keys = [k for k in old if sources[k[0]].endswith(".csv") == csv]
        if keys:
            result["standing"][label] = dict(
                **counts(keys),
                by_delay_ms={str(t): counts([k for k in keys if k[2] == t]) for t in (0, 20, 40)},
                by_clip={c: counts([k for k in keys if k[0] == c]) for c in sorted({k[0] for k in keys})},
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "control", "candidate", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = compare(
        json.loads(args.manifest.read_text())["clips"],
        json.loads(args.control.read_text()),
        json.loads(args.candidate.read_text()),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
