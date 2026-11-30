"""Use a short rolling physics horizon to construct PM01 speed-teacher trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import wandb

from pm01 import native_speed


class SpeedPlanner:
    def __init__(self):
        self.decisions = []

    def command(self, teacher, gait, tick, damping, cap, push):
        if tick < 120 or (tick - 120) % 80:
            return cap, push
        options = list(
            dict.fromkeys(
                [
                    (cap, push),
                    (1.0, 0.12),
                    (1.15, 0.12),
                    (1.3, 0.12),
                    (1.4, 0.12),
                    (1.46, 0.05),
                    (1.18, 0.20),
                ]
            )
        )
        scores = []
        for velocity, ankle in options:
            trial = gait.fork(teacher.model)
            speeds = []
            for t in range(tick, tick + 200):
                speeds.append(teacher.step(trial, t, damping, True, velocity, ankle, True))
                if trial.data.qpos[2] < 0.48 or trial.data.xmat[teacher.base, 8] < 0.7:
                    break
            if len(speeds) < 200:
                score = -3 + len(speeds) / 200
            else:
                forward = np.array(speeds[30:]).reshape(-1, 2).mean(axis=1)
                # Target margin while discouraging unstable over-speed predictions.
                score = min(np.median(forward) - 2.0, np.quantile(forward, 0.1) - 1.7)
                score -= 0.12 * abs(np.mean(forward) - 2.25)
            scores.append(float(score))
        best = int(np.argmax(scores))
        if scores[0] >= 0.05 and scores[best] - scores[0] < 0.08:
            best = 0
        picked = options[best]
        self.decisions.append(dict(tick=tick, cap=picked[0], push=picked[1], margin=scores[best]))
        return picked


def run_case(task):
    condition, use_planner = task
    planner = SpeedPlanner() if use_planner else None
    result = native_speed.teacher.measure(
        (*condition, True, 1.3, 0.12), compensate=True, planner=planner
    )
    if planner:
        result["decisions"] = planner.decisions
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "gait", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--residual", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        p.error("Positive worker count required")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    conditions = [
        (seed, d, profile)
        for seed in (131001, 131002, 132001, 132002)
        for d in (0, 20, 40)
        for profile in ("nominal", "sdk")
    ]
    with (
        ProcessPoolExecutor(
            a.workers, initializer=native_speed.init_worker, initargs=(a.sdk, a.gait, a.residual)
        ) as pool,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="native-speed-receding-physics",
            dir=str(a.output.parent),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):
        cases = list(pool.map(run_case, [(c, True) for c in conditions]))
        baseline = list(pool.map(run_case, [(c, False) for c in conditions[:12]]))
        report = dict(
            control=baseline,
            validation=cases[:12],
            confirmation=cases[12:],
            forecast_seconds=2.0,
            replan_seconds=0.8,
            eligible=all(r["fast"] for r in cases),
            wandb=run.url,
        )
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(a.output)
        for key in ("control", "validation", "confirmation"):
            rows = report[key]
            run.summary.update(
                {
                    key + "/fast": sum(r["fast"] for r in rows),
                    key + "/completed": sum(r["completed"] for r in rows),
                }
            )
        if not a.no_wandb:
            run.save(
                str(a.output.resolve()), base_path=str(a.output.parent.resolve()), policy="now"
            )


if __name__ == "__main__":
    main()
