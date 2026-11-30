"""Learn a bilateral speed-feedback policy in the original serial MuJoCo dynamics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import wandb

from pm01 import native_speed


def episode(task):
    condition, weights = task
    return native_speed.teacher.measure(
        (*condition, True, 1.3, 0.12), compensate=True, feedback=weights
    )


def rank(rows):
    # Saturate positive margins so easy fast trajectories cannot hide slow ones.
    fast = sum(r["fast"] for r in rows)
    margins = [
        min(0.12, r["median_mps"] - 2, r["p10_mps"] - 1.7) if r["completed"] else -1.5 for r in rows
    ]
    return (
        fast,
        sum(r["completed"] for r in rows),
        float(np.mean(margins) + 0.3 * np.quantile(margins, 0.2)),
    )


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "gait", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--residual", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--generations", type=int, default=16)
    p.add_argument("--directions", type=int, default=8)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if min(a.generations, a.directions, a.workers) < 1:
        p.error("Positive trial sizes required")
    a.out.mkdir(exist_ok=True, parents=True)
    if (a.out / "selected.npy").exists() or (a.out / "progress.json").exists():
        p.error("Use a fresh trial directory")
    rng = np.random.default_rng(42113)
    weights = np.zeros((3, 8))
    np.save(a.out / "initial.npy", weights)
    trace = []
    with (
        ProcessPoolExecutor(
            a.workers, initializer=native_speed.init_worker, initargs=(a.sdk, a.gait, a.residual)
        ) as pool,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="native-gait-bilateral-speed-feedback",
            dir=str(a.out),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):

        def panels(candidates, seeds):
            conditions = [
                (seed, d, k) for seed in seeds for d in (0, 20, 40) for k in ("nominal", "sdk")
            ]
            results = list(pool.map(episode, [(c, w) for w in candidates for c in conditions]))
            n = len(conditions)
            return [results[j : j + n] for j in range(0, len(results), n)]

        for gen in range(a.generations):
            noise = rng.normal(size=(a.directions, 3, 8)) * (
                0.15 - 0.08 * gen / max(1, a.generations - 1)
            )
            candidates = np.concatenate([[weights], weights + noise, weights - noise])
            scores = [rank(rows) for rows in panels(candidates, [121000 + gen])]
            ranked = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
            choices = [
                weights,
                candidates[ranked[0]],
                candidates[ranked[1]],
                np.mean(candidates[ranked[:3]], axis=0),
            ]
            guards = panels(choices, [122001, 122002, 122003])
            index = max(range(len(choices)), key=lambda i: rank(guards[i]))
            weights = choices[index].copy()
            trace.append(
                dict(
                    generation=gen + 1,
                    selected=index,
                    guard=[rank(r) for r in guards],
                    train=scores,
                )
            )
            np.save(a.out / ("step_%03d.npy" % (gen + 1)), weights)
            write(a.out / "progress.json", dict(generation=gen + 1, trace=trace))
            run.log(
                dict(
                    generation=gen + 1,
                    guard_fast=rank(guards[index])[0],
                    guard_conditions=len(guards[index]),
                )
            )
        # Lock weights before drawing independently perturbed starts.
        np.save(a.out / "selected.npy", weights)
        control, validation = panels([None, weights], [123001, 123002])
        confirmation = panels([weights], [124001, 124002])[0]
        report = dict(
            validation=validation,
            control=control,
            confirmation=confirmation,
            eligible=all(r["fast"] for r in validation + confirmation),
            trace=trace,
            selected_sha256=native_speed.sha(a.out / "selected.npy"),
            parent_residual_sha256=native_speed.sha(a.residual) if a.residual else None,
            wandb=run.url,
        )
        write(a.out / "complete.json", report)
        for name, rows in [
            ("control", control),
            ("validation", validation),
            ("confirmation", confirmation),
        ]:
            run.summary.update(
                {
                    name + "/fast": rank(rows)[0],
                    name + "/complete": rank(rows)[1],
                    name + "/conditions": len(rows),
                }
            )
        if not a.no_wandb:
            for name in ("complete.json", "selected.npy", "initial.npy"):
                run.save(
                    str((a.out / name).resolve()), base_path=str(a.out.resolve()), policy="now"
                )


if __name__ == "__main__":
    main()
