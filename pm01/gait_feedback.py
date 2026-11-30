"""Paired test of drive damping compensation and heading feedback for a speed teacher."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path

import numpy as np
import wandb

from pm01 import native_speed


def episode(task):
    condition, (compensate, steer) = task
    return native_speed.teacher.measure(condition, compensate=compensate, steer=steer)


def score(rows):
    return (
        sum(r["fast"] for r in rows),
        sum(r["completed"] for r in rows),
        float(
            np.mean(
                [
                    min(r["median_mps"] - 2, r["p10_mps"] - 1.7) if r["completed"] else -2
                    for r in rows
                ]
            )
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "gait", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--residual", type=Path)
    p.add_argument(
        "--fixed",
        action="store_true",
        help="Evaluate the compensated controller without fitting settings",
    )
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(
            a.workers, initializer=native_speed.init_worker, initargs=(a.sdk, a.gait, a.residual)
        ) as pool,
        wandb.init(
            project=a.project,
            name="native-speed-drive-feedback",
            group=os.getenv("PM01_GROUP"),
            dir=str(a.output.parent),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):

        def panel(params, seeds):
            conditions = [
                (seed + a.seed_offset, d, k, True, 1.3, 0.12)
                for seed in seeds
                for d in (0, 20, 40)
                for k in ("nominal", "sdk")
            ]
            return list(pool.map(episode, [(c, params) for c in conditions]))

        training = []
        selected = (True, False)
        if not a.fixed:
            settings = list(itertools.product((False, True), repeat=2))
            training = [panel(v, [100201, 100202]) for v in settings]
            selected = settings[max(range(len(settings)), key=lambda i: score(training[i]))]
        control = panel((False, False), [101201, 101202])
        validation = panel(selected, [101201, 101202])
        confirmation = panel(selected, [102201, 102202])
        report = dict(
            train=training,
            selected=selected,
            control=control,
            validation=validation,
            confirmation=confirmation,
            reference_eligible=all(r["fast"] for r in validation + confirmation),
            wandb=run.url,
        )
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(a.output)
        for key, rows in [
            ("control", control),
            ("validation", validation),
            ("confirmation", confirmation),
        ]:
            fast, completed, _ = score(rows)
            run.summary.update(
                {key + "/fast": fast, key + "/completed": completed, key + "/cases": len(rows)}
            )
        if not a.no_wandb:
            run.save(
                str(a.output.resolve()), base_path=str(a.output.parent.resolve()), policy="now"
            )


if __name__ == "__main__":
    main()
