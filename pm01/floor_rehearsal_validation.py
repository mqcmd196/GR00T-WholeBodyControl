"""Validate the frozen zero-delay get-up planner on floor references from separate people."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_approach_command import loaded_hold
from pm01.floor_queue_feedback import QueueProbe
from pm01.floor_reference_phase import choose_command
from pm01.floor_start_probe import load_floor_references
from pm01.floor_task_rehearsal import MAX_DONORS, PLAN_SEEDS, RAW, commands_for, execute, rehearse, retention
from pm01.fresh_floor_geometry import candidates
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

GROUPS = {"first": [7516001, 7516002], "second": [7516101, 7516102]}
MODES = ("baseline", "linear", "lead", "predict", "planned")


def verify_geometry(panel_path, catalog, work, rehearsal, previous):
    panel = read(panel_path)
    reports = read(panel_path.parent / "geometry.json")
    training = read(work / "data/manifest.json")["clips"] + read(work / "lying-training-panel.json")["motions"]
    donors = read(rehearsal / "plan.json")["donors"]
    sources = {r["key"]: r for r in candidates(read(catalog), training, donors, read(previous / "partial.json"))}
    if (
        panel["split"] != "validation"
        or panel["independent_test_used"]
        or panel["catalog"] != digest(catalog)
        or panel["training"] != digest(rehearsal / "verified.json")
        or panel["previous"] != digest(previous / "partial.json")
        or panel["geometry"] != digest(panel_path.parent / "geometry.json")
        or set(reports) != set(sources)
        or panel["sources"] != {k: r["source"] for k, r in sources.items()}
        or panel["people"] != dict(Counter(r["actor"] for r in sources.values()))
    ):
        raise ValueError("Fresh validation geometry or subject coverage changed")
    expected = {key for rep in reports.values() for key, quality in rep["geometry"].items() if quality["accepted"]}
    rows = panel["motions"]
    if expected != {r["key"] for r in rows} or len(rows) != len(expected):
        raise ValueError("Incomplete geometry-passing windows")
    for r in rows:
        src = sources[r["original_key"]]
        record = reports[r["original_key"]]
        if (
            r["subject"] != src["actor"]
            or r["source"] != src["source"]
            or r["source_sha256"] != record["source_sha256"]
            or r["split"] != "validation"
            or r["sha256"] != digest(r["path"])
        ):
            raise ValueError("Window identity or frozen physical reference changed")
    return rows


def summarize(results):
    counts = Counter()
    people = defaultdict(Counter)
    recordings = defaultdict(Counter)
    for r in results.values():
        for c in r["checks"]:
            if not c["linear"] == c["lead"] == c["predict"]:
                raise ValueError("Zero-delay identity changed")
            for m in MODES:
                x = c[m]
                if loaded_hold(x["hold"]) != x["task_hold"] or x["native_hold"] != (
                    x["task_hold"] and x["first_failure"] is None
                ):
                    raise ValueError("Physical and original-clock outcomes are inconsistent")
                endpoints = dict(
                    floor_start=x["hold"]["floor_start"], task_hold=x["task_hold"], native_hold=x["native_hold"]
                )
                for end, val in endpoints.items():
                    k = m + "_" + end
                    counts[k] += int(val)
                    people[r["subject"]][k] += int(val)
                    recordings[r["source"]][k] += int(val)
        for out, k in ((people, r["subject"]), (recordings, r["source"])):
            out[k]["windows"] += 1
            out[k]["scored_starts"] += len(r["checks"])
    return dict(
        counts=dict(counts), people=dict(people), recordings=dict(recordings), gate=retention(results, 0, GROUPS)
    )


@torch.inference_mode()
def run(work, rehearsal, previous, catalog, panel, output):
    torch.set_num_threads(1)
    training = read(rehearsal / "plan.json")
    receipt = read(rehearsal / "verified.json")
    a = read(rehearsal / "audit.json")
    ck = work / "teacher/update-2400.pt"
    if (
        a["gates"] != receipt["gates"]
        or not a["gates"]["0"]["eligible"]
        or a["gates"]["40"]["eligible"]
        or a["plan"] != digest(rehearsal / "plan.json")
        or a["partial"] != digest(rehearsal / "partial.json")
        or training["teacher"] != digest(ck)
        or training["plan_seeds"] != list(PLAN_SEEDS)
        or training["max_donors"] != MAX_DONORS
        or a["split"] != "train"
        or a["independent_test_used"]
    ):
        raise ValueError("Expected the verified separate-start, zero-delay training decision")
    rows = verify_geometry(panel, catalog, work, rehearsal, previous)
    donors = training["donors"]
    bank = [r for r in read(work / "achieved-panel.json")["motions"] if r["key"] in donors]
    if len(bank) != len(donors) or training["bank"] != digest(work / "achieved-panel.json"):
        raise ValueError("Achieved training command bank changed")
    plan = dict(
        panel=digest(panel),
        training=digest(rehearsal / "verified.json"),
        teacher=digest(ck),
        donors=donors,
        targets=[r["key"] for r in rows],
        split="validation",
        delays=[0],
        planning_seeds=list(PLAN_SEEDS),
        scoring_seeds=GROUPS,
        independent_test_used=False,
    )
    if (output / "plan.json").exists() and read(output / "plan.json") != plan:
        raise ValueError("Frozen protocol changed")
    write(output / "plan.json", plan)
    ph = digest(output / "plan.json")
    cfg = settings()
    sdk = QueueProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    actor = load_actor(ck, student=False)
    refs = load_floor_references(cfg, rows + bank)
    locks = {}
    for row in rows:
        key = row["key"]
        path = output / key / "decision.json"
        if not path.exists():
            native = refs[key]
            _, _, _, _, scores = choose_command(row, refs, donors, sdk, cfg)
            ranked = sorted(scores, key=lambda k: (scores[k], k))[:MAX_DONORS]
            commands = commands_for(native, ranked, refs)

            def simulate(command, seed):
                return execute(sdk, cfg, actor, native, commands[command], seed, 0)

            started = time.monotonic()
            pick = rehearse([RAW, *ranked], PLAN_SEEDS, simulate)
            write(
                path,
                dict(plan=ph, ranked=ranked, scores=scores, choice=pick, planning_s=time.monotonic() - started),
            )
        if read(path)["plan"] != ph:
            raise ValueError("Decision belongs to another plan")
        locks[key] = digest(path)
        write(output / "planning-progress.json", dict(plan=ph, choices=locks))
    frozen = output / "locked.json"
    lock = dict(plan=ph, choices=locks)
    if frozen.exists() and read(frozen) != lock:
        raise ValueError("Choices changed after scoring started")
    write(frozen, lock)
    lh = digest(frozen)
    results = {}
    for row in rows:
        key = row["key"]
        path = output / key / "case.json"
        decision_path = output / key / "decision.json"
        if digest(decision_path) != locks[key]:
            raise ValueError("Command selection changed")
        if not path.exists():
            dec = read(decision_path)
            choice = dec["choice"]
            selected = choice["selected"]
            first = dec["ranked"][0]
            native = refs[key]
            cmd = commands_for(native, dec["ranked"], refs)
            planning_states = {s["state"] for attempt in choice["attempts"] for s in attempt["samples"]}
            checks = []
            for seed in (*GROUPS["first"], *GROUPS["second"]):
                c = dict(seed=seed, delay_ms=0)
                states = set()
                for name, command, mode in (
                    ("baseline", RAW, "ordinary"),
                    ("linear", first, "ordinary"),
                    ("lead", first, "lead"),
                    ("predict", first, "predict"),
                    ("planned", selected, "ordinary"),
                ):
                    c[name], state = execute(sdk, cfg, actor, native, cmd[command], seed, 0, mode)
                    states.add(state)
                if len(states) != 1 or states & planning_states or not c["linear"] == c["lead"] == c["predict"]:
                    raise ValueError("Physical scoring is unpaired or overlaps a planning state")
                if (selected == RAW and c["planned"] != c["baseline"]) or (
                    selected == first and c["planned"] != c["linear"]
                ):
                    raise ValueError("Locked command replay disagrees")
                c["state"] = states.pop()
                checks.append(c)
            if len({c["state"] for c in checks}) != 4:
                raise ValueError("Scoring starts collapsed")
            write(
                path,
                dict(
                    locked=lh,
                    subject=row["subject"],
                    source=row["source"],
                    frames=row["frames"],
                    support=row["target_support"],
                    command=selected,
                    checks=checks,
                ),
            )
        r = read(path)
        if r["locked"] != lh:
            raise ValueError("Stale validation evidence")
        results[key] = r
        write(output / "partial.json", dict(locked=lh, results=results))
    if not results:
        write(output / "partial.json", dict(locked=lh, results={}))
    write(
        output / "audit.json",
        dict(
            plan=ph,
            locked=lh,
            partial=digest(output / "partial.json"),
            **summarize(results),
            split="validation",
            delay_ms=0,
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "rehearsal", "previous", "catalog", "panel", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
