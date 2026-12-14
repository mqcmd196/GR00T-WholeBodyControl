"""Compare paired SDK and PhysX state errors at 100 and 200 ms of identical floor commands."""

import argparse
from pathlib import Path

import numpy as np

from pm01.paths import digest, read, write


def summarize(cases, trials):
    """Check for reproducible plant improvements on failed sources, with successful controls."""
    baseline = trials["implicit_5ms"]
    groups = sorted({c["group"] for c in cases})
    results = {}
    for name, arm in trials.items():
        by_group = {}
        for group in groups:
            indices = [i for i, c in enumerate(cases) if c["group"] == group]
            changes = {}
            series = {}
            for tick in (5, 10):
                winner = {}
                for i in indices:
                    old = baseline[i]["errors"]["angle_deg"][tick]
                    new = arm[i]["errors"]["angle_deg"][tick]
                    c = cases[i]
                    winner.setdefault(c["source"], {})[c["delay_ms"]] = (
                        old >= 3 and old - new >= 1 and new <= 0.75 * old
                    )
                if any(set(ms) != {0, 40} for ms in winner.values()):
                    raise ValueError("Each source requires both delays")
                changes[tick] = sorted(k for k, ms in winner.items() if all(ms.values()))
                series[tick] = {
                    field: dict(
                        candidate_median=float(np.median([arm[i]["errors"][field][tick] for i in indices])),
                        baseline_median=float(
                            np.median([baseline[i]["errors"][field][tick] for i in indices])
                        ),
                        mean_paired_change=float(
                            np.mean(
                                [
                                    arm[i]["errors"][field][tick] - baseline[i]["errors"][field][tick]
                                    for i in indices
                                ]
                            )
                        ),
                    )
                    for field in ("root_m", "angle_deg", "joint_rms_rad", "landmark_max_m")
                }
            by_group[group] = dict(conditions=len(indices), matched_sources=changes, metrics=series)
        successes = by_group["successful_floor"]["metrics"]
        preserve = all(
            m["angle_deg"]["mean_paired_change"] <= 1 and m["landmark_max_m"]["mean_paired_change"] <= 0.01
            for m in successes.values()
        )
        roll = by_group["roll"]
        failed = by_group["failed_floor"]
        replicate = len(roll["matched_sources"][10]) >= 4 and len(failed["matched_sources"][10]) >= 2
        corroborate = all(
            g["metrics"][5]["angle_deg"]["mean_paired_change"] <= 0
            and g["metrics"][10]["landmark_max_m"]["mean_paired_change"] <= 0
            for g in (roll, failed)
        )
        results[name] = dict(
            groups=by_group,
            preserve=preserve,
            replicate=replicate,
            corroborate=corroborate,
            qualifies=replicate and corroborate and preserve,
        )
    return results


def analyze(trace, replays, output):
    data = read(trace)
    cases = data["cases"]
    trials = {}
    for f in replays:
        r = read(f)
        if (
            r["trace"] != digest(trace)
            or r["independent_test_used"]
            or not r["parameter_readback"]
            or not 0 <= r["max_start_velocity"] <= 1e-5
            or len(r["cases"]) != len(cases)
        ):
            raise ValueError("Invalid physics receipt")
        ms = round(1000 * r["physics_dt"])
        if ms not in (2, 5) or abs(ms / 1000 - r["physics_dt"]) > 1e-9 or r["substeps"] * ms != 20:
            raise ValueError("Physics and policy intervals disagree")
        for name in ("implicit", "explicit"):
            key = f"{name}_{ms}ms"
            if key in trials:
                raise ValueError("Duplicate physics configuration")
            for c, p in zip(cases, r["cases"], strict=True):
                if any(c[k] != p[k] for k in ("key", "group", "source", "delay_ms")):
                    raise ValueError("Unpaired SDK and physics conditions")
                for seq in p[name]["errors"].values():
                    if len(seq) != 11 or not np.isfinite(seq).all() or np.min(seq) < 0:
                        raise ValueError("Invalid physical tracking error")
            trials[key] = [p[name] for p in r["cases"]]
    if len(trials) != 4:
        raise ValueError("Expected two time steps and two drive modes")
    scores = summarize(cases, trials)
    singles = [k for k in ("explicit_5ms", "implicit_2ms") if scores[k]["qualifies"]]

    def rank(k):
        roll = scores[k]["groups"]["roll"]
        return (-len(roll["matched_sources"][10]), roll["metrics"][10]["angle_deg"]["candidate_median"], k)

    best = (
        min(singles, key=rank) if singles else "explicit_2ms" if scores["explicit_2ms"]["qualifies"] else None
    )
    write(
        output,
        dict(
            conditions=len(cases),
            trace=digest(trace),
            physics={p.name: digest(p) for p in replays},
            scores=scores,
            candidate_for_training=best,
            independent_test_used=False,
            common_sonic_adopted=False,
            scope="Open-loop 200 ms plant diagnostic using training recordings.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--replays", type=Path, nargs=2, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    analyze(args.trace, args.replays, args.output)
