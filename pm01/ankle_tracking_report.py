"""Compare ankle tracking on identical control frames across two SDK sensor adapters."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from pm01.paths import read, write


def compare(parent, candidate):
    for field in ("policy_sha256", "plan_sha256", "split", "ankle_dropout", "input"):
        if parent[field] != candidate[field]:
            raise ValueError(f"Different evaluation conditions: {field}")
    bilateral = parent.get("simultaneous_ankle_dropout_frames", 0)
    if candidate.get("simultaneous_ankle_dropout_frames", 0) != bilateral:
        raise ValueError("Both panels must use the same bilateral outage schedule")
    if not parent.get("measure_ankles") or not candidate.get("measure_ankles"):
        raise ValueError("Both panels must record actual ankle trajectories")

    def cases(panel):
        rows = {(r["clip"], r["damping"], r["delay_ms"]): r for r in panel["cases"]}
        if len(rows) != panel["summary"]["conditions"] or len(rows) != len(panel["cases"]):
            raise ValueError("Incomplete or duplicate SDK trials")
        return rows

    old, new = map(cases, (parent, candidate))
    if old.keys() != new.keys():
        raise ValueError("Mismatched SDK clip, damping or delay")
    groups = defaultdict(lambda: np.zeros(5))
    for key, original in old.items():
        next_row = new[key]
        total = round(original["duration_s"] * 50)
        if original["duration_s"] != next_row["duration_s"]:
            raise ValueError("The paired references have different lengths")
        values = []
        for row in (original, next_row):
            xyz = np.asarray(row["ankle_squared_error_m2"])
            z = np.asarray(row["ankle_world_height_error_m"])
            if (
                xyz.shape != z.shape
                or xyz.shape != (round(row["survival_s"] * 50), 2)
                or not np.isfinite(xyz).all()
                or not np.isfinite(z).all()
                or (xyz < 0).any()
            ):
                raise ValueError("Invalid ankle measurements")
            values.append((xyz, np.square(z)))
        ticks = min(len(x[0]) for x in values)
        starts = (total // 4, total // 4 if bilateral else total // 2)
        for side, start in enumerate(starts):
            periods = {"all": slice(0, ticks)}
            if parent["ankle_dropout"] or bilateral:
                end = start + (bilateral or 20)
                periods.update(
                    missing=slice(start, min(end, ticks)),
                    restored=slice(end, min(end + 20, ticks)),
                )
            for name, period in periods.items():
                count = len(range(ticks)[period])
                if count:
                    groups[name] += [count, *(np.sum(a[:ticks, side][period]) for model in values for a in model)]
    paired = {}
    for name, totals in groups.items():
        old_xyz, old_z, new_xyz, new_z = 100 * np.sqrt(totals[1:] / totals[0])
        paired[name] = dict(
            measured_feet_frames=int(totals[0]),
            long_position_cm=old_xyz,
            long_height_cm=old_z,
            short_position_cm=new_xyz,
            short_height_cm=new_z,
        )
    return dict(
        completed=[p["summary"]["completed"] for p in (parent, candidate)],
        n=len(old),
        paired=paired,
        policy=parent["policy_sha256"],
        weights=[p["input_weights_sha256"] for p in (parent, candidate)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", type=Path, required=True, help="SDK panel for the benchmark buffer")
    parser.add_argument("--short", type=Path, required=True, help="SDK panel with the shorter lookahead")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(read(args.long), read(args.short)))
