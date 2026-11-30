"""Select a speed-teacher command using a finite simulation preview from the initial state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import wandb

from pm01 import native_speed


def evaluate(task):
    seed, delay, profile, cap, preview = task
    opts = dict(ticks=650, speed_window=(350, 650)) if preview else {}
    return native_speed.teacher.measure(
        (seed, delay, profile, True, cap, 0.12), compensate=True, **opts
    )


def margin(row):
    if not row["completed"]:
        return row["seconds"] - 20
    return min(row["median_mps"] - 2, row["p10_mps"] - 1.7)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "gait", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--residual", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    a = p.parse_args()
    if a.workers < 1:
        p.error("Positive number of workers required")
    caps = (1.0, 1.1, 1.2, 1.3, 1.4)
    conditions = [
        (seed, d, profile)
        for seed in (112011, 112012, 113011, 113012)
        for d in (0, 20, 40)
        for profile in ("nominal", "sdk")
    ]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(
            a.workers, initializer=native_speed.init_worker, initargs=(a.sdk, a.gait, a.residual)
        ) as pool,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="native-speed-physical-preview",
            dir=str(a.output.parent),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):
        # Each preview is a separate copy of the known simulation plant. No observed
        # future states, clip IDs, or outcomes from the 10 s executions enter the choice.
        forecasts = list(pool.map(evaluate, [(*c, cap, True) for c in conditions for cap in caps]))
        picked = [
            max(forecasts[i : i + len(caps)], key=margin)["command_cap"]
            for i in range(0, len(forecasts), len(caps))
        ]
        executions = list(
            pool.map(
                evaluate, [(*c, cap, False) for c, cap in zip(conditions, picked, strict=True)]
            )
        )
        baseline = list(pool.map(evaluate, [(*c, 1.3, False) for c in conditions[:12]]))
        report = dict(
            control=baseline,
            validation=executions[:12],
            confirmation=executions[12:],
            forecast_seconds=6.5,
            forecast_scoring_seconds=[3.5, 6.5],
            forecast_trials=forecasts,
            selected_caps=picked,
            reference_eligible=all(r["fast"] for r in executions),
            wandb=run.url,
        )
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(a.output)
        for key, rows in [
            ("control", baseline),
            ("validation", executions[:12]),
            ("confirmation", executions[12:]),
        ]:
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
