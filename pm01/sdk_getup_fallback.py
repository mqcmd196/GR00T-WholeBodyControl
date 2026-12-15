"""Evaluate a primary-first recovery planner on fresh perturbations of known SDK motions."""

import argparse
from copy import copy
from pathlib import Path
from time import perf_counter

import mujoco
import torch

from pm01.eval_sdk_getup import evaluate
from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.roll_to_knee import PREP
from pm01.sdk_getup_preview import load_teacher
from pm01.sdk_getup_routing import HORIZON, MODES, choose, forecast, qualifies, state_id, summarize

FRESH = range(9183401, 9183409)
SUPPORT = 25  # Same half-second of foot-only support as strict_rise.
METHODS = ("primary", "nominal", "rounded", "eager_nominal", "eager_rounded")


def fallback(ranks):
    eager = choose(ranks)
    return 0 if ranks[0][0] >= SUPPORT else eager


@torch.inference_mode()
def decide(sdk, data, nets, mode, *, compare=False):
    """Commit before computing any unnecessary forecasts for the eager comparator."""
    if mode not in MODES or len(nets) != 4:
        raise ValueError("Expected an SDK measurement mode and four fixed policies")
    start = perf_counter()
    sim = copy(data)
    if mode == "rounded":
        sim.qpos[sdk.q] = sim.qpos[sdk.q].round(3)
        mujoco.mj_forward(sdk.m, sim)
    initial = state_id(sim)
    ranks = [forecast(sdk, sim, nets[0])]
    if ranks[0][0] >= SUPPORT:
        chosen = 0
    else:
        ranks.extend(forecast(sdk, sim, net) for net in nets[1:])
        chosen = choose(ranks)
    used = len(ranks)
    elapsed = perf_counter() - start
    if compare and used == 1:
        ranks.extend(forecast(sdk, sim, net) for net in nets[1:])
    if initial != state_id(sim) or (compare and fallback(ranks) != chosen):
        raise ValueError("Changed simulation state or committed policy")
    return dict(chosen=chosen, ranks=ranks, forecasts=used, elapsed_s=elapsed, state=initial)


def plan_start(sdk, ref, nets, seed):
    sdk.seed = seed
    sdk.reset_ref = ref
    data = sdk.init(ref)
    reset = state_id(data)
    decisions = {mode: decide(sdk, data, nets, mode, compare=True) for mode in MODES}
    if reset != state_id(data) or reset != decisions["nominal"]["state"]:
        raise ValueError("Forecast changed the plant")
    return dict(reset=reset, decisions=decisions)


def retrospective(parent, hashes):
    """Use frozen outcomes only for the 64 starts that motivated the change."""
    audit = read(parent / "audit.json")
    routes = read(parent / "routes.json")
    if (
        audit["independent_test_used"]
        or audit["delay_ms"] != 0
        or digest(parent / "routes.json") != audit["routes"]
        or digest(parent / "cases.json") != audit["cases"]
        or routes["teachers"] != hashes
        or routes["ticks"] != HORIZON
    ):
        raise ValueError("Historical comparison provenance mismatch")
    rows = read(parent / "cases.json")
    for r, route in zip(rows, routes["routes"], strict=True):
        if any(r[key] != x for key, x in route.items()):
            raise ValueError("Historical choice changed")
        for mode in MODES:
            dec = route["decisions"][mode]
            if choose(dec["ranks"]) != dec["chosen"] or r[mode] != r["controls"][str(dec["chosen"])]:
                raise ValueError("Eager route mismatch")
            r["eager_" + mode] = r[mode]
            r[mode] = r["controls"][str(fallback(dec["ranks"]))]
    result = {}
    for split, count in (("known", 28), ("probe", 36)):
        group = [r for r in rows if r["split"] == split]
        if len(group) != count:
            raise ValueError("Missing historical starts")
        result[split] = {m: summarize(group, m) for m in METHODS}
    return result, {r["reset"] for r in rows}


def comparison(rows, method):
    result = summarize(rows, method)
    gains, losses, people = [], [], {}
    for r in rows:
        field = "task_hold" if r["group"] == "roll" else "strict_hold"
        delta = int(r[method][field]) - int(r["primary"][field])
        if delta:
            (gains if delta > 0 else losses).append([r["key"], r["seed"]])
        if r["group"] == "roll":
            people[r["person"]] = people.get(r["person"], 0) + delta
    result.update(gained_vs_primary=gains, lost_vs_primary=losses, roll_net_by_person=people)
    return result


def advance_allowed(history, fresh):
    primary = fresh["primary"]
    exact = fresh["nominal"]
    return (
        qualifies(history["known"], history["probe"])
        and exact["roll_loaded"] > primary["roll_loaded"]
        and exact["knee_strict"] >= primary["knee_strict"]
        and sum(n > 0 for n in exact["roll_net_by_person"].values()) >= 2
    )


def selected_indices(decisions):
    indices = {"primary": 0}
    for mode in MODES:
        dec = decisions[mode]
        if dec["chosen"] != fallback(dec["ranks"]):
            raise ValueError("Recorded decision disagrees with the frozen fallback rule")
        indices[mode] = dec["chosen"]
        indices["eager_" + mode] = choose(dec["ranks"])
    return indices


@torch.inference_mode()
def run(teachers, assignment, roll_panel, knee_panel, parent, work, preflight=False):
    work.mkdir(parents=True, exist_ok=True)
    if any((work / name).exists() for name in ("preflight.json", "progress.json", "routes.json")):
        raise FileExistsError(work)
    torch.set_num_threads(1)
    cfg = settings()
    sdk = robot(cfg)
    nets = [load_teacher(p) for p in teachers]
    hashes = [read(p / "selection.json")["sha256"] for p in teachers]
    spec = read(teachers[0] / "dataset.json")
    if (spec["roll_panel"], spec["knee_panel"]) != (digest(roll_panel), digest(knee_panel)):
        raise ValueError("Training panels changed")
    keys = set(spec["knee_keys"])
    panel = read(roll_panel)["motions"] + [r for r in read(knee_panel)["motions"] if r["key"] in keys]
    if (
        len(panel) != 14
        or len({r["key"] for r in panel}) != 14
        or len(keys) != 6
        or any(r["split"] != "train" for r in panel)
    ):
        raise ValueError("Expected fourteen known training records")
    refs = load_floor_references(cfg, panel)
    assigned = read(assignment)["assigned"]
    ends = {k: len(refs[k]["future"]) if k in keys else PREP + len(refs[assigned[k]]["future"]) for k in refs}
    history, old_states = retrospective(parent, hashes)
    if len(old_states) != 64:
        raise ValueError("Historical states were not distinct")
    if preflight:
        k = spec["fit"][0]
        preview = plan_start(sdk, refs[k], nets, 0)
        for src, net in zip(teachers, nets, strict=True):
            step = read(src / "selection.json")["update"]
            archived = next(r for r in read(src / "fit-probes.json") if r["update"] == step)["roll"][0]
            actual = evaluate(sdk, cfg, net, refs[k], 0, ends[k])
            if actual != archived or actual["reset"] != preview["reset"]:
                raise ValueError("Original training controls failed to reproduce")
        write(work / "preflight.json", dict(reproduced=len(nets), plan=preview, teachers=hashes, history=history))
        return
    plans = []
    for row in panel:
        k = row["key"]
        for seed in FRESH:
            trial = plan_start(sdk, refs[k], nets, seed)
            plans.append(
                dict(key=k, seed=seed, person=row["subject"], group="knee" if k in keys else "roll", **trial)
            )
            write(work / "progress.json", dict(planned=len(plans), scored=0))
    fresh_states = {r["reset"] for r in plans}
    if len(fresh_states) != len(panel) * len(FRESH) or fresh_states & old_states:
        raise ValueError("Repeated or previously evaluated start")
    write(work / "routes.json", dict(routes=plans, teachers=hashes, ticks=HORIZON, support=SUPPORT))
    frozen = digest(work / "routes.json")
    scored = []
    for row in read(work / "routes.json")["routes"]:
        k = row["key"]
        indices = selected_indices(row["decisions"])
        controls = {}
        for i in sorted(set(indices.values())):
            c = evaluate(sdk, cfg, nets[i], refs[k], row["seed"], ends[k])
            if c["reset"] != row["reset"]:
                raise ValueError("Plant reset differed from forecast source")
            controls[i] = c
        outcomes = {method: controls[i] for method, i in indices.items()}
        scored.append(dict(row, prior=[], indices=indices, **outcomes))
        write(work / "progress.json", dict(planned=len(plans), scored=len(scored)))
    if digest(work / "routes.json") != frozen:
        raise ValueError("Forecast commitments changed")
    write(work / "cases.json", scored)
    fresh = {m: comparison(scored, m) for m in METHODS}
    write(
        work / "audit.json",
        dict(
            history=history,
            fresh=fresh,
            eligible=advance_allowed(history, fresh),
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
