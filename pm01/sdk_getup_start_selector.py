"""Choose a fixed PM01 get-up teacher from the measured stationary start in the official SDK."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from pm01.eval_sdk_getup import StandCommand, evaluate
from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.roll_to_knee import PREP
from pm01.sdk_getup_preview import load_teacher

FIT_SEEDS = range(8642000, 8642016)
NEIGHBORS = 8
WIDTH = 33


def observe_start(sdk, data):
    lo, hi = sdk.limits
    # Equal mean-square weight for each sensor block, irrespective of channel count.
    return np.r_[
        (data.qpos[sdk.q] - sdk.offset) / (hi - lo) / np.sqrt(24),
        data.xmat[sdk.base, 6:9] / np.sqrt(3),
        data.xpos[sdk.base, 2],
        sdk.contact_state.fractions(sdk.m, data).clip(-2, 2) / np.sqrt(5),
    ]


class StartSelector:
    def __init__(self, observations, outcomes):
        self.x = np.asarray(observations, dtype=np.float64)
        self.y = np.asarray(outcomes, dtype=np.float64)
        if (
            self.x.ndim != 2
            or self.x.shape[1] != WIDTH
            or len(self.x) < NEIGHBORS
            or self.y.shape != (len(self.x), 4)
            or not np.isfinite(self.x).all()
            or not np.isin(self.y, (0, 1)).all()
        ):
            raise ValueError("Expected paired physical outcomes for four teachers and finite start measurements")

    def predict(self, start):
        x = np.asarray(start, dtype=np.float64)
        if x.shape != (WIDTH,) or not np.isfinite(x).all():
            raise ValueError("Invalid SDK start observation")
        dist = np.linalg.norm(self.x - x, axis=1)
        exact = dist == 0
        if exact.any():
            neighbors = np.flatnonzero(exact)
            scores = self.y[neighbors].mean(axis=0)
        else:
            cutoff = np.partition(dist, NEIGHBORS - 1)[NEIGHBORS - 1]
            neighbors = np.flatnonzero(dist <= cutoff)
            scores = np.average(self.y[neighbors], axis=0, weights=1 / dist[neighbors])
        return int(np.argmax(scores)), scores.tolist(), neighbors.tolist()


class StartCommand(StandCommand):
    def __init__(self, nets, end, native_end, selector=None):
        super().__init__(nets[0], end, native_end)
        self.nets = nets
        self.selector = selector
        self.start = None
        self.decision = None

    def at(self, obs, ref, t, data, sdk):
        if t == 0:
            self.start = observe_start(sdk, data)
            if self.selector is not None:
                begin = perf_counter_ns()
                chosen, scores, neighbors = self.selector.predict(self.start)
                self.decision = dict(
                    chosen=chosen,
                    scores=scores,
                    neighbors=neighbors,
                    selection_ms=(perf_counter_ns() - begin) / 1e6,
                )
                self.net = self.nets[chosen]
        return super().at(obs, ref, t, data, sdk)


def paired_start(sdk, cfg, nets, ref, seed, boundary):
    start = None
    cases = []
    for net in nets:
        actor = StartCommand([net], boundary, len(ref["future"]))
        c = evaluate(sdk, cfg, net, ref, seed, boundary, controller=actor)
        if start is None:
            start = actor.start.copy()
        elif cases[0]["reset"] != c["reset"] or not np.array_equal(start, actor.start):
            raise ValueError("Teacher rollouts started in different physical states")
        cases.append(c)
    if start is None:
        raise ValueError("At least one teacher is required")
    return start.tolist(), cases


def build_selector(rows):
    return StartSelector([r["observation"] for r in rows], [r["labels"] for r in rows])


def person_folds(rows):
    folds = []
    for person in sorted({r["person"] for r in rows}):
        fit = [r for r in rows if r["person"] != person]
        model = build_selector(fit)
        for r in rows:
            if r["person"] != person:
                continue
            chosen, _, _ = model.predict(r["observation"])
            folds.append(
                dict(
                    person=person,
                    key=r["key"],
                    seed=r["seed"],
                    chosen=chosen,
                    selected=r["labels"][chosen],
                    primary=r["labels"][0],
                    any_fixed=any(r["labels"]),
                )
            )
    return folds


@torch.inference_mode()
def run(teachers, assignment, roll_panel, knee_panel, prior, work, preflight=False):
    marker = "preflight.json" if preflight else "fit-rows.json"
    if (work / marker).exists() or (not preflight and (work / "selector.npz").exists()):
        raise FileExistsError(work / marker)
    torch.set_num_threads(1)
    cfg = settings()
    sdk = robot(cfg)
    nets = [load_teacher(p) for p in teachers]
    data = read(teachers[0] / "dataset.json")
    if digest(roll_panel) != data["roll_panel"] or digest(knee_panel) != data["knee_panel"]:
        raise ValueError("Motion panels differ from training records")
    keys = data["knee_keys"]
    rows = read(roll_panel)["motions"] + [r for r in read(knee_panel)["motions"] if r["key"] in keys]
    fit = [r for r in rows if r["key"] in data["fit"] + keys]
    if (
        (len(rows), len(fit), len(set(r["key"] for r in rows))) != (14, 9, 14)
        or any(r["split"] != "train" for r in rows)
        or any(r["subject"] == data["reserved"] for r in fit)
    ):
        raise ValueError("Expected the fixed training panel with the reserved person excluded from fitting")
    refs = load_floor_references(cfg, rows)
    donors = read(assignment)["assigned"]
    ends = {k: len(refs[k]["future"]) if k in keys else PREP + len(refs[donors[k]]["future"]) for k in refs}
    if preflight:
        key = data["fit"][0]
        observation, cases = paired_start(sdk, cfg, nets, refs[key], 0, ends[key])
        for folder, c in zip(teachers, cases, strict=True):
            step = read(folder / "selection.json")["update"]
            matched = next(p for p in read(folder / "fit-probes.json") if p["update"] == step)
            if c != matched["roll"][0]:
                raise ValueError("Fit-control replay differs")
        if len(observation) != WIDTH:
            raise ValueError("Unexpected start feature layout")
        # Exercise the committed-controller path as well as fixed-teacher inference.
        # A synthetic fixture chooses the last teacher; no score from this check enters fitting.
        fixture = StartSelector(np.tile(observation, (NEIGHBORS, 1)), np.tile([0, 0, 0, 1], (NEIGHBORS, 1)))
        actor = StartCommand(nets, ends[key], len(refs[key]["future"]), fixture)
        committed = evaluate(sdk, cfg, None, refs[key], 0, ends[key], controller=actor)
        if actor.decision["chosen"] != 3 or committed != cases[3]:
            raise ValueError("Selected and fixed SDK paths differ")
        write(
            work / marker,
            dict(
                record=key,
                seed=0,
                reset=cases[0]["reset"],
                controls_reproduced=len(cases),
                committed_reproduced=True,
                observation=observation,
                teacher_updates=[read(p / "selection.json")["update"] for p in teachers],
            ),
        )
        return
    fit_rows = []
    for row in fit:
        key = row["key"]
        metric = "strict_hold" if key in keys else "task_hold"
        for seed in FIT_SEEDS:
            x, results = paired_start(sdk, cfg, nets, refs[key], seed, ends[key])
            fit_rows.append(
                dict(
                    key=key,
                    person=row["subject"],
                    seed=seed,
                    reset=results[0]["reset"],
                    observation=x,
                    labels=[p[metric] for p in results],
                    outcomes=results,
                )
            )
            write(work / "fit-progress.json", dict(starts=len(fit_rows), physics_trials=len(fit_rows) * len(nets)))
        write(work / marker, fit_rows)
    hashes = {r["reset"] for r in fit_rows}
    if len(hashes) != len(fit_rows) or len(fit_rows) != 144:
        raise ValueError("Training contains duplicate or missing initial states")
    selector = build_selector(fit_rows)
    path = work / "selector.npz"
    with path.open("xb") as fp:
        np.savez(fp, observations=selector.x, outcomes=selector.y)
    with np.load(path, allow_pickle=False) as fitted:
        selector = StartSelector(fitted["observations"], fitted["outcomes"])
    write(
        work / "fit.json",
        dict(
            selector=digest(path),
            rows=digest(work / marker),
            trained_starts=len(hashes),
            teachers=[read(p / "selection.json")["sha256"] for p in teachers],
            person_folds=person_folds(fit_rows),
        ),
    )

    baseline = [read(p / "score.json") for p in teachers]
    archive = read(prior)["cases"]
    if any(
        s["independent_test_used"] or s["selection"] != digest(p / "selection.json")
        for s, p in zip(baseline, teachers, strict=True)
    ):
        raise ValueError("Invalid fixed-policy score provenance")
    results = []
    for row in rows:
        key = row["key"]
        knee = key in keys
        field = "strict_hold" if knee else "task_hold"
        records = [s["knee"][key] if knee else s["results"][key]["cases"] for s in baseline]
        for archived in zip(*records, strict=True):
            seed = archived[0]["seed"]
            if seed in FIT_SEEDS or archived[0]["reset"] in hashes:
                raise ValueError("Evaluation start was used in fitting")
            x, controls = paired_start(sdk, cfg, nets, refs[key], seed, ends[key])
            if any(any(c[k] != saved[k] for k in c) for c, saved in zip(controls, archived, strict=True)):
                raise ValueError(f"Baseline did not reproduce {key}/{seed}")
            prior_row = next(r for r in archive if (r["key"], r["seed"]) == (key, seed))
            if controls[0]["reset"] != prior_row["reset"] or [c[field] for c in controls] != [
                prior_row["prior"][i] for i in (0, 1, 2, 5)
            ]:
                raise ValueError("Historical controls or reset mismatch")
            actor = StartCommand(nets, ends[key], len(refs[key]["future"]), selector)
            c = evaluate(sdk, cfg, None, refs[key], seed, ends[key], controller=actor)
            chosen = actor.decision["chosen"]
            if controls[chosen] != c or not np.array_equal(x, actor.start):
                raise ValueError("Committed policy and fixed-policy trajectory differ")
            results.append(
                dict(
                    key=key,
                    person=row["subject"],
                    fit_record=key in data["fit"] + keys,
                    group="knee" if knee else "roll",
                    observation=x,
                    decision=actor.decision,
                    previous=prior_row["prior"],
                    controls=controls,
                    measured=c,
                )
            )
            write(work / "cases.json", results)
    rolls = [r for r in results if r["group"] == "roll"]
    knees = [r for r in results if r["group"] == "knee"]
    if (len(rolls), len(knees), len({(r["key"], r["measured"]["seed"]) for r in results})) != (16, 12, 28):
        raise ValueError("Incomplete paired evaluation")
    people = sorted(
        {r["person"] for r in rolls if all(s["measured"]["task_hold"] for s in rolls if s["key"] == r["key"])}
    )
    losses = [
        [r["key"], r["measured"]["seed"]] for r in rolls if any(r["previous"]) and not r["measured"]["task_hold"]
    ]
    m = dict(
        knee_strict=sum(r["measured"]["strict_hold"] for r in knees),
        roll_loaded=sum(r["measured"]["task_hold"] for r in rolls),
        roll_native=sum(r["measured"]["native_hold"] for r in rolls),
        roll_boundary=sum(r["measured"]["hold"]["source_recovered"] for r in rolls),
        reserved_loaded=sum(r["measured"]["task_hold"] for r in rolls if r["person"] == data["reserved"]),
        lost=len(losses),
        control_replays=len(results) * len(teachers),
        fit_rollouts=len(fit_rows) * len(teachers),
    )
    write(
        work / "audit.json",
        dict(
            metrics=m,
            eligible=m["knee_strict"] == 12 and not losses and len(people) >= 2 and data["reserved"] in people,
            losses=losses,
            people=people,
            fit=digest(work / "fit.json"),
            cases=digest(work / "cases.json"),
            delay_ms=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teachers", type=Path, nargs=4, required=True)
    for name in ("assignment", "roll-panel", "knee-panel", "prior", "work"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--preflight", action="store_true")
    run(**vars(p.parse_args()))
