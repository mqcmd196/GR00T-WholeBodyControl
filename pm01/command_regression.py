"""Compare an exported controller with the packaged PM01 on the same physical starts."""

import argparse
from itertools import product
import math
from pathlib import Path
from types import SimpleNamespace

from pm01.verify_recipe import require

# Use the walking and stop sequence documented in README and the initial
# perturbations of the first mixed-gait validation route. No policy-specific
# heading or slowdown fit is transferred to the new controller.
WALK = (
    (100, "stand", 0),
    (250, "forward", 0),
    (250, "left", 0),
    (250, "backward", 0),
    (250, "right", 0),
    (200, "stand", 0),
)
SEEDS = (807121, 900517)
DELAYS = (0, 20, 40)
STARTS = tuple(product(SEEDS, ("nominal", "sdk"), DELAYS))


def walk_result(row):
    from pm01.check_directional_course import passed

    segments = row["segments"]
    require(row["requested_frames"] == sum(s[0] for s in WALK), "Different walking horizon")
    ticks = row["received_frames"]
    require(0 < ticks <= row["requested_frames"], "Invalid control frame count")
    require(not row["completed"] or ticks == row["requested_frames"], "Truncated successful walk")
    checks = []
    start = 0
    for duration, name, face in WALK:
        if start >= ticks:
            break
        require(len(checks) < len(segments), "Missing walking command")
        segment = segments[len(checks)]
        require(
            (segment["start"], segment["gait"], segment["facing_deg"]) == (start, name, face),
            "Unexpected walking command",
        )
        # If tracking stops on the last tick of a command, the next command
        # never arrived. drive() marks its last open interval unfinished.
        complete = start + duration <= ticks and segment["end"] == start + duration
        if start + duration < ticks or row["completed"]:
            require(complete, "Different segment boundary")
        require(segment["finished"] == complete, "Unexpected segment duration")
        if complete:
            require(
                all(math.isfinite(v) for v in (*segment["body_velocity_mps"], segment["facing_error_deg"])),
                "Invalid body velocity or facing",
            )
        checks.append(passed(segment))
        start += duration
    require(len(checks) == len(segments), "Extra walking command")
    stopped = bool(row["completed"] and len(checks) == len(WALK) and checks[-1])
    return dict(
        completed=row["completed"],
        survival_s=row["survival_s"],
        passed=bool(stopped and all(checks)),
        segment_pass=checks,
        reached_stop=len(checks) == len(WALK),
        stopped=stopped,
        final_speed_mps=math.hypot(*segments[-1]["body_velocity_mps"])
        if len(checks) == len(WALK) and segments[-1]["finished"]
        else None,
    )


def running_results(report):
    import numpy as np

    require(
        report["entry_frames"] == 150 and report["command_mps"] == 2.2 and tuple(report["seeds"]) == SEEDS,
        "Different running command",
    )
    table = {}
    for row in report["cases"]:
        delay = row["external_delay_ms"]
        key = row["seed"], row["damping"], delay
        require(key in STARTS and key not in table, "Duplicate or unexpected run")
        require(
            row["mode"] == "floor20" and row["added_buffer_ms"] == max(0, 20 - delay),
            "Different transit delay",
        )
        effective = max(delay, 20)
        samples = row["velocity_xy_m_s"]
        require(0 < len(samples) <= 650 and (not row["completed"] or len(samples) == 650), "Truncated run")
        require(all(math.isfinite(v) for xy in samples for v in xy), "Invalid measured velocity")
        forward = [xy[0] for xy in samples[300:600]]
        med, low = np.quantile(forward, [0.5, 0.1]) if len(forward) == 300 else (None, None)
        ok = bool(row["completed"] and med >= 2 and low >= 1.7)
        require(
            (med, low, ok) == (row["median_mps"], row["p10_mps"], row["sustained"]),
            "Running score differs from measured motion",
        )
        table[key] = dict(
            completed=row["completed"],
            survival_s=row["survival_s"],
            passed=ok,
            effective_ms=effective,
            median_mps=med,
            p10_mps=low,
        )
    require(set(table) == set(STARTS), "Missing run")
    for seed, gain, delay in STARTS:
        if delay == 0:
            require(table[seed, gain, 0] == table[seed, gain, 20], "Inconsistent minimum transit")
    return table


def compare(before, after):
    require(set(before) == set(after) == set(STARTS), "Unmatched conditions")

    def counts(keys, field):
        a = {k for k in keys if before[k][field]}
        b = {k for k in keys if after[k][field]}
        return dict(trials=len(keys), baseline=len(a), candidate=len(b), gained=len(b - a), lost=len(a - b))

    def summarize(keys):
        return {
            field: counts(keys, field) for field in ("completed", "passed", "stopped") if field in before[keys[0]]
        }

    result = dict(
        **summarize(STARTS),
        by_external_delay_ms={str(d): summarize([k for k in STARTS if k[2] == d]) for d in DELAYS},
        cases=[
            dict(seed=k[0], damping=k[1], external_delay_ms=k[2], baseline=before[k], candidate=after[k])
            for k in STARTS
        ],
    )
    if "effective_ms" in before[STARTS[0]]:
        result["distinct_effective_conditions"] = summarize([k for k in STARTS if k[2] != 0])
    return result


def evaluate(work, candidate, output):
    from pm01 import fast_command, sim_suite
    from pm01.check_directional_course import commands
    from pm01.directional_commands import drive
    from pm01.paths import digest, read, write

    sim_suite.verify(work)
    baseline = work / "controller/last.pt"
    bank = work / "references/walking.npz"
    run = work / "references/run-2p2.npz"
    paths = dict(baseline=baseline, candidate=candidate, bank=bank, run=run)
    hashes = {name: digest(path) for name, path in paths.items()}
    require(hashes["baseline"] != hashes["candidate"], "Choose a different controller")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "inputs.json", dict(hashes=hashes, seeds=SEEDS, walk=WALK, buffer="floor20"))
    walks, runs = [], []
    for label in ("baseline", "candidate"):
        policy = paths[label]
        table = {}
        for seed, gain, ms in STARTS:
            out = output / f"{label}-walk-{seed}-{gain}-{ms}.json"
            drive(
                SimpleNamespace(
                    policy=policy,
                    bank=bank,
                    seed=seed,
                    damping=gain,
                    delay_ms=ms,
                    frames=sum(s[0] for s in WALK),
                    out=out,
                ),
                commands(WALK),
            )
            row = read(out)
            key = row["physical_seed"], row["damping"], row["delay_ms"]
            require(key == (seed, gain, ms), "Wrong physical start")
            require(
                row["policy_sha256"] == hashes[label] and row["bank_sha256"] == hashes["bank"], "Changed inputs"
            )
            table[key] = walk_result(row)
        walks.append(table)
        out = output / f"{label}-run.json"
        fast_command.run(
            SimpleNamespace(policy=policy, seeds=SEEDS, run_reference=run, buffer=["floor20"], output=out),
            record_velocity=True,
        )
        report = read(out)
        require(
            report["policy_sha256"] == hashes[label] and report["packed_sha256"] == hashes["run"],
            "Changed run inputs",
        )
        runs.append(running_results(report))
    require(all(hashes[k] == digest(p) for k, p in paths.items()), "Inputs changed during evaluation")
    write(
        output / "summary.json",
        dict(hashes=hashes, walk=compare(*walks), run=compare(*runs), independent_test_used=False),
    )


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    os.environ["PM01_WORK"] = str(work)
    os.environ["PM01_SDK"] = str(work / "sources/sdk")
    evaluate(work, args.candidate.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
