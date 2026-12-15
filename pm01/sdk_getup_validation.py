"""Validate the frozen nominal SDK recovery selector on previously unused people at zero delay."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import torch

from pm01.eval_sdk_getup import evaluate
from pm01.evaluate import settings
from pm01.floor_approach_command import loaded_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.roll_to_knee import CHECK
from pm01.sdk_getup_fallback import HORIZON, SUPPORT, advance_allowed, decide
from pm01.sdk_getup_geometry import PREVIOUS, REGIONS, unused
from pm01.sdk_getup_preview import load_teacher
from pm01.sdk_getup_routing import choose, state_id

# Most common logged scoring boundaries in the training panel. These clocks
# are independent of the 200-tick forecast and of the human recording length.
BOUNDARIES = {"upper": 177, "knee": 103}


def approved(parent, teachers):
    audit = read(parent / "audit.json")
    routes = read(parent / "routes.json")
    hashes = [read(p / "selection.json")["sha256"] for p in teachers]
    if (audit["delay_ms"] != 0 or audit["independent_test_used"] or not audit["eligible"]
            or not advance_allowed(audit["history"], audit["fresh"])
            or audit["routes"] != digest(parent / "routes.json") or audit["cases"] != digest(parent / "cases.json")
            or (routes["teachers"], routes["ticks"], routes["support"]) != (hashes, HORIZON, SUPPORT)):
        raise ValueError("Unqualified or changed training result")
    return hashes


def check_panel(rows, sources, seen):
    keys, files = set(), set()
    for r in rows:
        src = sources[r["original_key"]]
        if (r["subject"] in seen or r["subject"] in PREVIOUS or r["split"] != "validation"
                or r["target_support"] not in REGIONS or r["family"] != "floor"
                or r["key"] in keys or r["source_sha256"] in files or r["subject"] != src["actor"]
                or r["source"] != src["source"] or src["split"] != "validation" or src["mirrored"]):
            raise ValueError("Changed, duplicated or ineligible validation motion")
        keys.add(r["key"])
        files.add(r["source_sha256"])


def check_decision(decision):
    ranks = decision["ranks"]
    if not ranks or not all(0 <= a <= b <= HORIZON for a, b in ranks):
        raise ValueError("Missing or invalid forecast")
    kept = ranks[0][0] >= SUPPORT
    if len(ranks) != (1 if kept else 4) or len(ranks) != decision["forecasts"]:
        raise ValueError("Unexpected number of predictions")
    if decision["chosen"] != (0 if kept else choose(ranks)):
        raise ValueError("Unexpected backup assignment")


def metrics(rows, method):
    outcomes = [r[method] for r in rows]
    return dict(
        count=len(rows), people=len({r["person"] for r in rows}), recordings=len({r["key"] for r in rows}),
        floor_start=sum(c["hold"]["floor_start"] for c in outcomes),
        loaded=sum(bool(loaded_regions(c["hold"])) for c in outcomes),
        boundary=sum(c["hold"]["source_recovered"] for c in outcomes),
        strict=sum(c["strict_hold"] for c in outcomes), loaded_hold=sum(c["task_hold"] for c in outcomes),
        tracked=sum(c["tracked"] for c in outcomes), native_hold=sum(c["native_hold"] for c in outcomes),
        contacts=dict(Counter(g for c in outcomes for g in loaded_regions(c["hold"]))),
    )


def summarize(cases):
    pairs = {(r["key"], r["seed"]) for r in cases}
    if len(pairs) != len(cases) or pairs != {(r["key"], s) for r in cases for s in CHECK}:
        raise ValueError("Missing or repeated paired reset")
    groups = {}
    for group in BOUNDARIES:
        rows = [r for r in cases if r["group"] == group]
        field = "task_hold" if group == "upper" else "strict_hold"
        people, lost, gained = set(), [], []
        net = Counter()
        for row in rows:
            if all(s["nominal"][field] for s in rows if s["key"] == row["key"]):
                people.add(row["person"])
            delta = int(row["nominal"][field]) - int(row["primary"][field])
            net[row["person"]] += delta
            if delta:
                (gained if delta > 0 else lost).append([row["key"], row["seed"]])
        groups[group] = dict(primary=metrics(rows, "primary"), nominal=metrics(rows, "nominal"),
                             both=sorted(people), net_by_person=dict(net), lost=lost, gained=gained)
    upper, knee = groups["upper"], groups["knee"]
    qualified = (len(upper["both"]) >= 2 and bool(upper["gained"]) and not upper["lost"]
                 and knee["nominal"]["strict"] >= knee["primary"]["strict"])
    times = [row["decision"]["elapsed_s"] * 1000 for row in cases]
    return dict(groups=groups, eligible=qualified, insufficient_upper_people=upper["nominal"]["people"] < 2,
                forecasts=sum(row["decision"]["forecasts"] for row in cases),
                backups=sum(row["decision"]["chosen"] != 0 for row in cases),
                median_ms=median(times) if times else None, max_ms=max(times, default=None))


@torch.inference_mode()
def run(teachers, parent, catalog, panel, work):
    torch.set_num_threads(1)
    hashes = approved(parent, teachers)
    meta = read(panel)
    if (meta["split"] != "validation" or meta["independent_test_used"] or meta["catalog"] != digest(catalog)
            or meta["geometry"] != digest(panel.parent / "geometry.json")):
        raise ValueError("Unverified geometry panel")
    rows = meta["motions"]
    training = read(parent / "cases.json")
    check_panel(rows, unused(read(catalog)), {r["person"] for r in training})
    seen = {r["reset"] for r in training}
    cfg = settings()
    sdk = robot(cfg)
    nets = [load_teacher(p) for p in teachers]
    refs = load_floor_references(cfg, rows)
    work.mkdir(parents=True, exist_ok=False)
    plans = []
    for r in rows:
        key = r["key"]
        group = "knee" if r["target_support"] == "knee" else "upper"
        for seed in CHECK:
            sdk.seed = seed
            sdk.reset_ref = refs[key]
            data = sdk.init(refs[key])
            initial = state_id(data)
            decision = decide(sdk, data, nets, "nominal")
            check_decision(decision)
            if initial in seen or initial != decision["state"] or initial != state_id(data) or any(data.qvel):
                raise ValueError("Repeated, moving or changed reset")
            seen.add(initial)
            plans.append(dict(key=key, person=r["subject"], seed=seed, group=group, target=r["target_support"],
                              reset=initial, decision=decision, boundary=BOUNDARIES[group]))
            write(work / "progress.json", dict(planned=len(plans), scored=0))
    write(work / "routes.json", dict(teachers=hashes, panel=digest(panel), parent=digest(parent / "audit.json"),
                                     routes=plans, ticks=HORIZON, support=SUPPORT))
    frozen = digest(work / "routes.json")
    cases = []
    for row in read(work / "routes.json")["routes"]:
        def score(i):
            outcome = evaluate(sdk, cfg, nets[i], refs[row["key"]], row["seed"], row["boundary"])
            if (outcome["reset"] != row["reset"] or outcome["hold"]["hold_ticks"] != 100
                    or outcome["task_hold"] != loaded_hold(outcome["hold"])):
                raise ValueError("Physical replay mismatch")
            return outcome

        primary = score(0)
        chosen = row["decision"]["chosen"]
        cases.append(dict(row, primary=primary, nominal=score(chosen) if chosen else primary))
        write(work / "progress.json", dict(planned=len(plans), scored=len(cases)))
    if digest(work / "routes.json") != frozen:
        raise ValueError("Selection changed during measurement")
    write(work / "cases.json", cases)
    write(work / "audit.json", dict(**summarize(cases), routes=frozen, cases=digest(work / "cases.json"),
                                     delay_ms=0, split="validation", independent_test_used=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, nargs=4, required=True)
    for name in ("parent", "catalog", "panel", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
