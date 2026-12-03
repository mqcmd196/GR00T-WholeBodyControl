"""Measure how many physical training starts are needed for a delayed discrete jump in EDU SIM."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pm01.fit_hop_landing import LandingCommand, load_selection
from pm01.hop_action_bands import Demonstration
from pm01.hop_action_policy import PREFIX, ActionCorrection, fit, rank
from pm01.hop_stabilizer import HopSimulation
from pm01.paths import digest, write


def demonstration(task):
    ms, seed = task
    command = sim.command(ms)
    if ms == 40:
        command = LandingCommand(command, landing, sim.sdk, resume_tracking=True)
    recorder = Demonstration(command, sim.actor)
    row = sim.run(ms, "sdk", seed, recorder)
    example = None
    if row["success"] and row["completed"]:
        example = (np.arange(PREFIX), np.stack(recorder.inputs), np.stack(recorder.targets))
    return dict(seed=seed, **row), example


def evaluate(task):
    ms, seed, weights = task
    controller = sim.command(ms) if weights is None else ActionCorrection(weights, sim.actor)
    return dict(seed=seed, **sim.run(ms, "sdk", seed, controller))


def cases(pool, ms, seeds, weights):
    return list(pool.map(evaluate, ((ms, seed, weights) for seed in seeds), chunksize=4))


def run(args):
    global sim, landing
    sim = HopSimulation(args.policy, args.model, args.sources)
    ids = dict(
        policy=digest(args.policy), sources=digest(args.sources), command=digest(args.model / "command.npz")
    )
    landing = load_selection(args.landing, ids["policy"], ids["command"], ids["sources"])
    (ms, gain), previous = ActionCorrection.read(args.parent_40, ids["policy"], ids["sources"], ids["command"])
    if (ms, gain) != (40, "sdk"):
        raise ValueError("Expected the adopted 40 ms SDK correction")
    budgets = (64, 256, 640)
    train = list(range(2105430, 2105430 + max(budgets)))
    selection = list(range(2219430, 2219478))
    # The first two groups reproduce the prior validation for each band. The last two are new.
    old = {20: (817052, 882145), 40: (796100, 837610)}
    extra = (2301910, 2499610)
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "protocol.json",
        dict(
            **ids,
            parent_40=digest(args.parent_40),
            landing=digest(args.landing),
            train=train,
            selection=selection,
            training_budgets=budgets,
            validation_starts=old,
            new_validation_starts=extra,
            cohort_size=16,
            independent_test_used=False,
            criteria="Choose the budget on 48 training starts by strict jumps, landing, survival and clearance. "
            "For each delay, require at least as many strict jumps as the deployed command on EACH validation "
            "cohort of 16, and a strictly positive net gain on the two new groups.",
        ),
    )
    result = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for ms in (40, 20):
            parent = previous if ms == 40 else None
            examples, rows, stages = [], [], []
            for limit in budgets:
                for row, example in pool.map(
                    demonstration, ((ms, s) for s in train[len(rows) : limit]), chunksize=4
                ):
                    rows.append(row)
                    if example is not None:
                        examples.append(example)
                if len(examples) >= 2:
                    weights = fit(examples)
                    path = args.output / f"{ms}ms-{limit}.npz"
                    np.savez_compressed(path, **weights, **ids, prefix=PREFIX, delay_ms=ms, damping="sdk")
                    measured = cases(pool, ms, selection, weights)
                    stages.append(
                        dict(
                            starts=limit,
                            demonstrations=len(examples),
                            frames=PREFIX * len(examples),
                            rank=rank(measured),
                            selection=measured,
                            file=path.name,
                            sha256=digest(path),
                        )
                    )
                write(args.output / f"{ms}ms-training.json", dict(results=rows, stages=stages))
            if not stages:
                result[str(ms)] = dict(eligible=False, reason="No stage had two qualifying training jumps")
            else:
                best = max(stages, key=lambda r: r["rank"])
                write(args.output / f"{ms}ms-selection.json", best)
                _, chosen = ActionCorrection.read(
                    args.output / best["file"], ids["policy"], ids["sources"], ids["command"]
                )
                panels = []
                for first in (*old[ms], *extra):
                    seeds = range(first, first + 16)
                    pair = {k: cases(pool, ms, seeds, w) for k, w in (("parent", parent), ("student", chosen))}
                    scores = {k: rank(v) for k, v in pair.items()}
                    panels.append(dict(start=first, scores=scores, cases=pair))
                delta = [x["scores"]["student"][0] - x["scores"]["parent"][0] for x in panels]
                result[str(ms)] = dict(
                    selected=best["file"],
                    panels=panels,
                    changes=delta,
                    eligible=min(delta) >= 0 and sum(delta[-2:]) > 0,
                )
            write(args.output / "milestones.json", result)
    write(args.output / "audit.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("policy", "model", "sources", "landing", "parent-40", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Positive CPU worker count required")
    run(args)
