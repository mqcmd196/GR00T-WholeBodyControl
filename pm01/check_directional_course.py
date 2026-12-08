"""Replay and score mixed run, stop and direction commands on the official PM01 simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pm01.directional_commands import GAITS, drive
from pm01.paths import WORK, read, write

AXES = dict(zip(GAITS, ((1, 0), (-1, 0), (0, 1), (0, -1)), strict=True))


def passed(segment):
    if not segment["accepted"] or not segment["finished"] or abs(segment["facing_error_deg"]) > 20:
        return False
    velocity = segment["body_velocity_mps"]
    gait = segment["gait"]
    if gait == "stand":
        return bool(np.linalg.norm(velocity) <= 0.15)
    if gait == "run":
        return velocity[0] >= 2.0 and abs(velocity[1]) <= 0.30
    x, y = AXES[gait]
    return bool(np.dot(velocity, [x, y]) >= 0.22 and abs(np.dot(velocity, [-y, x])) <= 0.18)


def commands(segments):
    frame = 0
    for duration, gait, facing in segments:
        if (
            not isinstance(duration, int)
            or duration <= 0
            or gait not in (*GAITS, "stand", "run")
            or not np.isfinite(facing)
        ):
            raise ValueError("Expected positive integer control ticks, a supported gait and a finite heading")
        for tick in range(duration):
            packet = {"frame": frame}
            if tick == 0:
                packet.update(gait=gait, facing_deg=facing)
            yield json.dumps(packet)
            frame += 1


def replay(case, *, output):
    course, seed, gain, ms, mode = case
    out = output / f"{course['name']}-{seed}-{gain}-{ms}-{mode}.json"
    seq = course["segments"]
    if any(a[1:] == b[1:] for a, b in zip(seq, seq[1:])):
        raise ValueError("Merge consecutive identical commands into one interval")
    drive(
        SimpleNamespace(
            policy=WORK / "controller/last.pt",
            bank=WORK / "references/walking.npz",
            run_reference=WORK / "references/run-2p2.npz",
            run_calibration=WORK / "references/run-course.json",
            frames=sum(row[0] for row in seq),
            delay_ms=ms,
            damping=gain,
            seed=seed,
            run_target_ramp=mode == "ramp",
            single_support_run=mode in ("single-support", "continuous-turn", "continuous-turn-nominal-ramp"),
            steer_while_running=mode in ("continuous-turn", "continuous-turn-nominal-ramp"),
            ramp_nominal_run=mode == "continuous-turn-nominal-ramp",
            out=out,
        ),
        commands(seq),
    )
    actual = read(out)
    segments = actual["segments"]
    return dict(
        file=out.name,
        completed=actual["completed"],
        segment_pass=[passed(x) for x in segments],
        passed=bool(actual["completed"] and len(segments) == len(seq) and all(map(passed, segments))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--course", type=Path, default=Path(__file__).with_name("config") / "mixed_gait_validation.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--delay-ms", type=int, nargs="+", choices=(0, 20, 40), default=[0])
    parser.add_argument("--damping", nargs="+", choices=("sdk", "nominal"), default=["sdk"])
    parser.add_argument(
        "--profiles", nargs="+",
        choices=("standard", "ramp", "single-support", "continuous-turn", "continuous-turn-nominal-ramp"),
        default=["standard", "ramp"]
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected at least one worker")
    courses = read(args.course)
    cases = [
        (c, s, g, ms, profile)
        for c in courses
        for s in c["seeds"]
        for g in args.damping
        for ms in args.delay_ms
        for profile in args.profiles
    ]
    ids = [(c["name"], *conditions) for c, *conditions in cases]
    if not cases or len(set(ids)) != len(ids) or any(Path(c["name"]).name != c["name"] for c in courses):
        parser.error("Expected distinct cases and safe course names")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        result = list(pool.map(partial(replay, output=args.output), cases))
    write(args.output / "summary.json", result)
