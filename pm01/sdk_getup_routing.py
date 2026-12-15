"""Choose a frozen get-up controller by forward dynamics in a private copy of the SDK state.

The nominal forecast deliberately shares the plant's dynamics. The separate rounded
forecast measures how much of this simulation-only result needs an exact state.
"""

import argparse
from collections import deque
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from pm01.eval_sdk_getup import evaluate, getup_observation, selection_rank
from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.plant import advance
from pm01.prepare_sdk_getup import robot
from pm01.roll_to_knee import CHECK, PREP
from pm01.sdk_getup_imitation import PROBE_SEEDS
from pm01.sdk_getup_policy import sdk_action
from pm01.sdk_getup_preview import load_teacher

HORIZON = 200
MODES = ("nominal", "rounded")


def stationary_rank(stable, xy):
    """Length of the terminal upright suffix with all pairs inside the drift diameter."""
    stable = np.asarray(stable)
    xy = np.asarray(xy, dtype=float)
    if (
        stable.ndim != 1
        or stable.dtype.kind != "b"
        or not len(stable)
        or xy.shape != (len(stable), 2)
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Incomplete forecast")
    suffix = 0
    for i in range(len(stable) - 1, -1, -1):
        if not stable[i] or (np.linalg.norm(xy[i:] - xy[i], axis=1) > 0.20).any():
            break
        suffix += 1
    return [suffix, int(stable.sum())]


def choose(ranks):
    if len(ranks) != 4 or any(not (0 <= a <= b <= HORIZON) for a, b in ranks):
        raise ValueError("Expected four complete forecasts")
    return max(range(len(ranks)), key=ranks.__getitem__)


def state_id(data):
    return sha256(np.r_[data.qpos, data.qvel].tobytes()).hexdigest()


def forecast(sdk, initial, net):
    data = copy(initial)
    previous = np.zeros(24)
    fifo = deque()
    stable = []
    xy = []
    for _ in range(HORIZON):
        obs = getup_observation(sdk, data, previous, net.actor[0].in_features)
        previous = sdk_action(sdk, net.actor(torch.from_numpy(obs)).numpy())
        advance(sdk, data, previous, fifo)
        contacts = sdk.floor_bodies(data)
        stable.append(
            bool(
                contacts
                and contacts <= sdk.feet
                and data.xpos[sdk.base, 2] > 0.65
                and data.xmat[sdk.base, 8] > 0.85
            )
        )
        xy.append(data.qpos[:2].copy())
    return stationary_rank(stable, xy)


@torch.inference_mode()
def route(sdk, data, nets, mode):
    if mode not in MODES:
        raise ValueError("Unknown state measurement mode")
    start = perf_counter()
    sim = copy(data)
    if mode == "rounded":
        sim.qpos[sdk.q] = sim.qpos[sdk.q].round(3)
        mujoco.mj_forward(sdk.m, sim)
    predicted = state_id(sim)
    ranks = [forecast(sdk, sim, net) for net in nets]
    if state_id(sim) != predicted:
        raise ValueError("Forecast mutated a shared initial condition")
    return dict(chosen=choose(ranks), ranks=ranks, state=predicted, elapsed_s=perf_counter() - start)


def plan(sdk, ref, nets, seed):
    sdk.seed = seed
    sdk.reset_ref = ref
    data = sdk.init(ref)
    before = state_id(data)
    decisions = {m: route(sdk, data, nets, m) for m in MODES}
    if before != state_id(data) or before != decisions["nominal"]["state"]:
        raise ValueError("Planner modified the original plant")
    return dict(reset=before, decisions=decisions)


def summarize(rows, method):
    roll = [r for r in rows if r["group"] == "roll"]
    knee = [r for r in rows if r["group"] == "knee"]
    both = sorted({r["person"] for r in roll if all(s[method]["task_hold"] for s in roll if s["key"] == r["key"])})
    losses = [[r["key"], r["seed"]] for r in roll if any(r["prior"]) and not r[method]["task_hold"]]
    rank = list(selection_rank([r[method] for r in roll], [r[method] for r in knee]))
    return dict(
        rank=rank,
        roll_loaded=rank[0],
        knee_strict=rank[1],
        roll_boundary=rank[2],
        roll_native=sum(r[method]["native_hold"] for r in roll),
        roll_strict=sum(r[method]["strict_hold"] for r in roll),
        reserved_loaded=sum(r[method]["task_hold"] for r in roll if r["person"] == "A416"),
        losses=losses,
        both=both,
    )


def qualifies(known, probes):
    routed = known["nominal"]
    return (
        routed["knee_strict"] == 12
        and not routed["losses"]
        and "A416" in routed["both"]
        and len(routed["both"]) >= 2
        and probes["nominal"]["rank"] > probes["primary"]["rank"]
    )


def index_history(rows):
    history = {(r["key"], r["case"]["seed"]): r for r in rows}
    if len(rows) != 28 or len(history) != 28 or any(not r["prior"] for r in rows):
        raise ValueError("Incomplete or duplicated original get-up comparisons")
    return history


@torch.inference_mode()
def run(teachers, assignment, roll_panel, knee_panel, parent, work, preflight=False):
    work.mkdir(parents=True, exist_ok=True)
    if any((work / name).exists() for name in ("preflight.json", "progress.json", "routes.json")):
        raise FileExistsError(work)
    torch.set_num_threads(1)
    cfg = settings()
    sdk = robot(cfg)
    nets = [load_teacher(p) for p in teachers]
    spec = read(teachers[0] / "dataset.json")
    if (spec["roll_panel"], spec["knee_panel"]) != (digest(roll_panel), digest(knee_panel)):
        raise ValueError("Motion panels differ from source")
    keys = set(spec["knee_keys"])
    panel = read(roll_panel)["motions"] + [r for r in read(knee_panel)["motions"] if r["key"] in keys]
    fit = [r for r in panel if r["key"] in keys or r["key"] in spec["fit"]]
    if (
        len(panel) != 14
        or len(fit) != 9
        or any(r["split"] != "train" for r in panel)
        or any(r["subject"] == "A416" for r in fit)
    ):
        raise ValueError("Only the established training panel is permitted")
    refs = load_floor_references(cfg, panel)
    donors = read(assignment)["assigned"]
    ends = {k: len(refs[k]["future"]) if k in keys else PREP + len(refs[donors[k]]["future"]) for k in refs}
    hashes = [read(p / "selection.json")["sha256"] for p in teachers]
    if preflight:
        key = spec["fit"][0]
        decision = plan(sdk, refs[key], nets, 0)
        for folder, net in zip(teachers, nets, strict=True):
            step = read(folder / "selection.json")["update"]
            fixed = next(r for r in read(folder / "fit-probes.json") if r["update"] == step)["roll"][0]
            out = evaluate(sdk, cfg, net, refs[key], 0, ends[key])
            if out != fixed or out["reset"] != decision["reset"]:
                raise ValueError("Physical controls did not reproduce")
        write(work / "preflight.json", dict(teachers=hashes, reproduced=len(nets), plan=decision))
        return

    routes = []
    for split, rows in (("probe", fit), ("known", panel)):
        for row in rows:
            k = row["key"]
            knee = k in keys
            for seed in PROBE_SEEDS if split == "probe" else (0, 267803) if knee else CHECK:
                routes.append(
                    dict(
                        split=split,
                        group="knee" if knee else "roll",
                        key=k,
                        seed=seed,
                        person=row["subject"],
                        **plan(sdk, refs[k], nets, seed),
                    )
                )
                write(work / "progress.json", dict(planned=len(routes), scored=0))
    if len(routes) != 64 or len({r["reset"] for r in routes}) != 64:
        raise ValueError("Missing or repeated initial states")
    write(work / "routes.json", dict(routes=routes, teachers=hashes, ticks=HORIZON))
    frozen = digest(work / "routes.json")

    # No historical outcome, tracking boundary or reference clock enters the selector.
    previous = read(parent / "audit.json")
    archive = read(parent / "probe-0.json")
    selection = read(parent / "selection.json")
    baseline = [read(p / "score.json") for p in teachers]
    if (
        previous["independent_test_used"]
        or previous["selection"] != digest(parent / "selection.json")
        or selection["primary"] != hashes[0]
        or archive["rank"] != selection["ranks"]["0"]
        or any(
            b["independent_test_used"] or b["selection"] != digest(p / "selection.json")
            for p, b in zip(teachers, baseline, strict=True)
        )
    ):
        raise ValueError("Unexpected control provenance")
    history = index_history(previous["reports"]["0"]["cases"])
    archive = archive["cases"]
    scored = []
    for row in read(work / "routes.json")["routes"]:
        key, seed = row["key"], row["seed"]
        known = row["split"] == "known"
        knee = row["group"] == "knee"
        indices = {0, *(row["decisions"][m]["chosen"] for m in MODES)}
        if known:
            indices = set(range(len(nets)))
            old = history[key, seed]
            prior = old["prior"]
            if old["case"]["reset"] != row["reset"]:
                raise ValueError("Different original reset")
        else:
            prior = []
        controls = {}
        for i in sorted(indices):
            c = evaluate(sdk, cfg, nets[i], refs[key], seed, ends[key])
            if row["reset"] != c["reset"]:
                raise ValueError("Scored and forecast source states differ")
            if known:
                base = baseline[i]
                earlier = base["knee"][key] if knee else base["results"][key]["cases"]
                stored = next(q for q in earlier if q["seed"] == seed)
                if any(stored[k] != value for k, value in c.items()):
                    raise ValueError("Fixed controller failed to reproduce")
            elif not i:
                saved = next(q for q in archive if (q["key"], q["seed"]) == (key, seed))
                if saved["case"] != c:
                    raise ValueError("Probe baseline failed to reproduce")
            controls[i] = c
        result = dict(row, prior=prior, primary=controls[0], controls=controls)
        for mode in MODES:
            chosen = row["decisions"][mode]["chosen"]
            # Re-run the committed feedback policy on the unmodified plant.
            actual = evaluate(sdk, cfg, nets[chosen], refs[key], seed, ends[key])
            if actual != controls[chosen]:
                raise ValueError("Committed command diverged from the fixed controller")
            result[mode] = actual
        scored.append(result)
        write(work / "progress.json", dict(planned=len(routes), scored=len(scored)))
    if frozen != digest(work / "routes.json"):
        raise ValueError("Committed routes changed")
    write(work / "cases.json", scored)
    summaries = {}
    for split in ("known", "probe"):
        rows = [r for r in scored if r["split"] == split]
        summaries[split] = {m: summarize(rows, m) for m in ("primary", *MODES)}
    write(
        work / "audit.json",
        dict(
            **summaries,
            eligible=qualifies(summaries["known"], summaries["probe"]),
            routes=frozen,
            cases=digest(work / "cases.json"),
            delay_ms=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", nargs=4, type=Path, required=True)
    for name in ("assignment", "roll-panel", "knee-panel", "parent", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(**vars(parser.parse_args()))
