"""Fit stance/swing leg targets using paired ten-second physical velocity trials."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import wandb

from pm01 import native_speed


def episode(args):
    condition, params = args
    return native_speed.teacher.measure(condition, stride=params)


def rank(rows):
    margins = [
        min(r["median_mps"] - 2, r["p10_mps"] - 1.7)
        if r["completed"]
        else -2 + (r["seconds"] - 10) * 0.05
        for r in rows
    ]
    return float(np.mean(margins) + 0.5 * np.mean(np.sort(margins)[: max(1, len(rows) // 3)]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sdk", "gait", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--residual", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if min(a.generations, a.workers) < 1:
        p.error("Positive generations and workers required")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(30822)
    lower = np.array([-0.4, -0.2, -0.4, -0.2, 0.85, -0.25])
    upper = np.array([0.4, 0.2, 0.4, 0.2, 1.46, 0.25])
    initial = np.array([0.0, 0.0, 0.0, 0.0, 1.3, 0.12])
    best = initial.copy()
    history = []
    with (
        ProcessPoolExecutor(
            a.workers, initializer=native_speed.init_worker, initargs=(a.sdk, a.gait, a.residual)
        ) as pool,
        wandb.init(
            project=a.project,
            name="native-speed-stance-swing",
            group=os.getenv("PM01_GROUP"),
            dir=str(a.output.parent),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):

        def measure(params, conditions):
            tasks = [
                ((seed, delay, profile, True, *v[4:]), v[:4])
                for v in params
                for seed, delay, profile in conditions
            ]
            rows = list(pool.map(episode, tasks))
            n = len(conditions)
            return [rows[i : i + n] for i in range(0, len(rows), n)]

        def panel(seeds):
            return [
                (seed, d, profile)
                for seed in seeds
                for d in (0, 20, 40)
                for profile in ("nominal", "sdk")
            ]

        for generation in range(a.generations):
            noise = (
                rng.normal(size=(4, 6))
                * (upper - lower)
                * (0.16 - 0.08 * generation / max(1, a.generations - 1))
            )
            params = np.vstack((best, best + noise, best - noise)).clip(lower, upper)
            # All candidates face the same start/profile/delay in a generation.
            scores = [rank(rows) for rows in measure(params, panel([90100 + generation]))]
            proposal = params[int(np.argmax(scores))]
            guard = measure([best, proposal], panel([90201, 90202]))
            if rank(guard[1]) > rank(guard[0]):
                best = proposal.copy()
            history.append(
                dict(
                    generation=generation + 1,
                    params=best.tolist(),
                    guard_scores=[rank(r) for r in guard],
                    scores=scores,
                )
            )
            run.log(dict(generation=generation + 1, train_margin_score=max(rank(r) for r in guard)))
        control, validation = measure([initial, best], panel([91201, 91202]))
        confirmation = measure([best], panel([92201, 92202]))[0]
        approved = all(r["fast"] for r in validation + confirmation)
        result = dict(
            train=history,
            control=control,
            validation=validation,
            confirmation=confirmation,
            selected=best.tolist(),
            residual_sha256=native_speed.sha(a.residual) if a.residual else None,
            eligible=approved,
            wandb=run.url,
        )
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(a.output)
        for k, rows in [
            ("parent", control),
            ("validation", validation),
            ("confirmation", confirmation),
        ]:
            run.summary.update(
                {
                    k + "/fast": sum(r["fast"] for r in rows),
                    k + "/completed": sum(r["completed"] for r in rows),
                    k + "/cases": len(rows),
                }
            )
        if not a.no_wandb:
            run.save(
                str(a.output.resolve()), base_path=str(a.output.parent.resolve()), policy="now"
            )


if __name__ == "__main__":
    main()
