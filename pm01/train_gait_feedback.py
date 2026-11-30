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
    condition, weights, target = task
    if target == "prior":
        native_speed.teacher.residual = weights
    return native_speed.teacher.measure(
        (*condition, True, 1.3, 0.12),
        compensate=True,
        feedback=weights if target == "feedback" else None,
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
    p.add_argument(
        "--target",
        choices=("feedback", "prior"),
        default="feedback",
        help="Fit a separate bilateral feedback term or fit the bootstrapped native residual in delayed, compensated dynamics",
    )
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
    tune_prior = a.target == "prior"
    if tune_prior and not a.residual:
        p.error("--target prior needs the bootstrapped --residual")
    rng = np.random.default_rng(42114 if tune_prior else 42113)
    initial = np.load(a.residual, allow_pickle=False) if tune_prior else np.zeros((3, 8))
    if tune_prior and (initial.shape != (12, 45) or not np.isfinite(initial).all()):
        raise ValueError("Invalid native residual")
    weights = initial.copy()
    offset = 31000 if tune_prior else 0
    np.save(a.out / "initial.npy", weights)
    trace = []
    with (
        ProcessPoolExecutor(
            a.workers, initializer=native_speed.init_worker, initargs=(a.sdk, a.gait, a.residual)
        ) as pool,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="native-gait-delayed-prior"
            if tune_prior
            else "native-gait-bilateral-speed-feedback",
            dir=str(a.out),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):

        def panels(candidates, seeds):
            conditions = [
                (seed + offset, d, k)
                for seed in seeds
                for d in (0, 20, 40)
                for k in ("nominal", "sdk")
            ]
            results = list(
                pool.map(episode, [(c, w, a.target) for w in candidates for c in conditions])
            )
            n = len(conditions)
            return [results[j : j + n] for j in range(0, len(results), n)]

        def selection_score(rows):
            fast, completed, margin = rank(rows)
            return (completed, fast, margin) if tune_prior else (fast, completed, margin)

        selected = initial.copy()
        if tune_prior:
            best = selection_score(panels([initial], [126001, 126002, 126003])[0])
        for gen in range(a.generations):
            sigma = (0.025 if tune_prior else 0.15) * (
                1 - (8 / 15) * gen / max(1, a.generations - 1)
            )
            noise = rng.normal(size=(a.directions, *weights.shape)) * sigma
            candidates = np.concatenate([[weights], weights + noise, weights - noise])
            scores = [selection_score(rows) for rows in panels(candidates, [121000 + gen])]
            ranked = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
            choices = [
                weights,
                candidates[ranked[0]],
                candidates[ranked[1]],
                np.mean(candidates[ranked[:3]], axis=0),
            ]
            seeds = [122001, 122002, 122003]
            if tune_prior:
                seeds = [122001 + 3 * gen + i for i in range(3)]
            guards = panels(choices, seeds)
            index = max(range(len(choices)), key=lambda i: selection_score(guards[i]))
            weights = choices[index].copy()
            if tune_prior and ((gen + 1) % 4 == 0 or gen + 1 == a.generations):
                metric = selection_score(panels([weights], [126001, 126002, 126003])[0])
                if metric > best:
                    best, selected = metric, weights.copy()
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
        if not tune_prior:
            selected = weights
        np.save(a.out / "selected.npy", selected)
        control, validation = panels([initial if tune_prior else None, selected], [123001, 123002])
        confirmation = panels([selected], [124001, 124002])[0]
        report = dict(
            target=a.target,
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
