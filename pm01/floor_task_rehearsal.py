"""Select an unassisted get-up command by simulating its complete task on separate starting poses."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_pose_transfer import align_reference
from pm01.floor_queue_feedback import QueueProbe
from pm01.floor_reference_phase import choose_command, run_case
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

RAW = "native"
PLAN_SEEDS = (0, 7514001, 7514002)
FRESH_SEEDS = (7514501, 7514502)
DELAYS = (0, 40)
MAX_DONORS = 4


def rehearse(options, seeds, simulate):
    """Return the first command that completes the physical task on every planning start."""
    if not options or options[0] != RAW or len(set(options)) != len(options):
        raise ValueError("Expected distinct commands with the source first")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Planning starts must be distinct")
    attempts = []
    for command in options:
        samples = []
        for seed in seeds:
            result, state = simulate(command, seed)
            samples.append(dict(seed=seed, state=state, result=result))
            if not result["task_hold"]:
                break
        passed = len(samples) == len(seeds) and all(x["result"]["task_hold"] for x in samples)
        attempts.append(dict(command=command, samples=samples, passed=passed))
        if passed:
            return dict(selected=command, qualified=True, attempts=attempts)
    return dict(selected=RAW, qualified=False, attempts=attempts)


def retention(results, delay, groups):
    """Each seed pair must reproduce two-person gains and retain every paired comparator success."""
    cohorts = {}
    for label, seeds in groups.items():
        if len(seeds) != 2 or len(set(seeds)) != 2:
            raise ValueError("Expected two distinct scoring starts")
        improved, lost = [], []
        controls = ("baseline", "linear", "lead", "predict")
        for key, r in results.items():
            cases = [c for c in r["checks"] if c["seed"] in seeds and c["delay_ms"] == delay]
            if len(cases) != 2 or {c["seed"] for c in cases} != set(seeds):
                raise ValueError("Incomplete paired scoring cases")
            if all(c["planned"]["task_hold"] for c in cases) and all(
                not all(c[m]["task_hold"] for c in cases) for m in controls
            ):
                improved.append(key)
            for c in cases:
                if not c["planned"]["task_hold"] and any(c[m]["task_hold"] for m in controls):
                    lost.append(dict(key=key, seed=c["seed"]))
        cohorts[label] = dict(improved=improved, lost=lost)
    replicated = sorted(set.intersection(*(set(g["improved"]) for g in cohorts.values())))
    people = sorted({results[k]["subject"] for k in replicated})
    recordings = sorted({results[k]["source"] for k in replicated})
    return dict(
        cohorts=cohorts,
        replicated=replicated,
        people=people,
        recordings=recordings,
        eligible=len(people) >= 2 and len(recordings) >= 2 and not any(g["lost"] for g in cohorts.values()),
    )


def commands_for(native, ranked, refs):
    commands = {RAW: (native, np.arange(len(native["future"])))}
    for k in ranked:
        aligned, _ = align_reference(refs[k], native)
        clock = np.rint(np.linspace(0, len(aligned["future"]) - 1, len(native["future"]))).astype(int)
        commands[k] = (aligned, clock)
    return commands


def execute(sdk, cfg, actor, native, command, seed, ms, mode="ordinary"):
    ref, clock = command
    sdk.mode = mode
    sdk.delay = ms // 20
    case = run_case(sdk, cfg, actor, native, ref, clock, seed, ms)
    fingerprint = hashlib.sha256(sdk.actual_initial.tobytes()).hexdigest()
    return case, fingerprint


@torch.inference_mode()
def run(work, queue_study, output):
    torch.set_num_threads(1)
    parent = read(queue_study / "plan.json")
    audit = read(queue_study / "audit.json")
    if (
        parent["split"] != "train"
        or audit["independent_test_used"]
        or audit["split"] != "train"
        or audit["selected"] is not None
        or audit["plan"] != digest(queue_study / "plan.json")
        or audit["partial"] != digest(queue_study / "partial.json")
    ):
        raise ValueError("Expected the measured unselected queue-feedback training experiment")
    checkpoint = work / "teacher/update-2400.pt"
    bank_path = work / "achieved-panel.json"
    source_path = work / "lying-training-panel.json"
    if any(
        digest(p) != parent["inputs"][k]
        for k, p in (("teacher", checkpoint), ("bank", bank_path), ("source", source_path))
    ):
        raise ValueError("Physical teacher or reference input changed")
    old_seeds = parent["seeds"]
    groups = {"archived": old_seeds, "fresh": list(FRESH_SEEDS)}
    all_seeds = [*PLAN_SEEDS, *old_seeds, *FRESH_SEEDS]
    if len(old_seeds) != 2 or len(all_seeds) != len(set(all_seeds)) or parent["delays"] != list(DELAYS):
        raise ValueError("Planning and scoring starts must be distinct")
    all_native = {r["key"]: r for r in read(source_path)["motions"]}
    rows = [all_native[k] for k in parent["targets"]]
    donors = parent["donors"]
    bank = [r for r in read(bank_path)["motions"] if r["key"] in donors]
    if (
        len(donors) != len(bank)
        or any(r["split"] != "train" for r in rows + bank)
        or len({r["source"] for r in rows}) != len(rows)
    ):
        raise ValueError("Expected verified distinct training recordings")
    protocol = dict(
        teacher=digest(checkpoint),
        prior=digest(queue_study / "audit.json"),
        source=digest(source_path),
        bank=digest(bank_path),
        donors=donors,
        targets=[r["key"] for r in rows],
        plan_seeds=list(PLAN_SEEDS),
        scoring_seeds=groups,
        delays=list(DELAYS),
        max_donors=MAX_DONORS,
        split="train",
        independent_test_used=False,
    )
    plan = output / "plan.json"
    if plan.exists() and read(plan) != protocol:
        raise ValueError("Protocol inputs changed")
    write(plan, protocol)
    plan_hash = digest(plan)
    cfg = settings()
    sdk = QueueProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    actor = load_actor(checkpoint, student=False)
    refs = load_floor_references(cfg, rows + bank)
    # Freeze every command selection before evaluating the first scoring perturbation.
    locks = {}
    for row in rows:
        key = row["key"]
        path = output / key / "decision.json"
        if not path.exists():
            native = refs[key]
            _, _, _, _, scores = choose_command(row, refs, donors, sdk, cfg)
            ranked = sorted(scores, key=lambda k: (scores[k], k))[:MAX_DONORS]
            commands = commands_for(native, ranked, refs)
            decisions = {}
            for ms in DELAYS:
                started = time.monotonic()

                def simulate_command(command, seed):
                    return execute(sdk, cfg, actor, native, commands[command], seed, ms)

                dec = rehearse([RAW, *ranked], PLAN_SEEDS, simulate_command)
                dec["planning_wall_s"] = time.monotonic() - started
                decisions[str(ms)] = dec
            write(
                path,
                dict(
                    plan=plan_hash,
                    subject=row["subject"],
                    source=row["source"],
                    ranked=ranked,
                    scores=scores,
                    decisions=decisions,
                ),
            )
        elif read(path)["plan"] != plan_hash:
            raise ValueError("Saved decision belongs to a different protocol")
        locks[key] = digest(path)
        write(output / "planning-progress.json", dict(plan=plan_hash, choices=locks))
    frozen = output / "locked.json"
    lock = dict(plan=plan_hash, choices=locks)
    if frozen.exists() and read(frozen) != lock:
        raise ValueError("Choices changed after scoring began")
    write(frozen, lock)
    lock_hash = digest(frozen)
    archived = read(queue_study / "partial.json")["results"]
    results = {}
    for row in rows:
        key = row["key"]
        path = output / key / "case.json"
        decision = read(output / key / "decision.json")
        if digest(output / key / "decision.json") != locks[key]:
            raise ValueError("Command selection changed")
        if not path.exists():
            native = refs[key]
            ranked = decision["ranked"]
            commands = commands_for(native, ranked, refs)
            if ranked[0] != archived[key]["donor"]:
                raise ValueError("Geometry ranking differs from the physical control")
            checks = []
            for ms in DELAYS:
                choice = decision["decisions"][str(ms)]
                planned_start_states = {s["state"] for attempt in choice["attempts"] for s in attempt["samples"]}
                for seed in (*old_seeds, *FRESH_SEEDS):
                    selected = choice["selected"]
                    c = dict(seed=seed, delay_ms=ms, command=selected)
                    initial = None
                    for name, command, mode in (
                        ("baseline", RAW, "ordinary"),
                        ("linear", ranked[0], "ordinary"),
                        ("lead", ranked[0], "lead"),
                        ("predict", ranked[0], "predict"),
                        ("planned", selected, "ordinary"),
                    ):
                        case, state = execute(sdk, cfg, actor, native, commands[command], seed, ms, mode)
                        if initial is None:
                            initial = state
                        if state != initial or state in planned_start_states:
                            raise ValueError("Unpaired or reused scoring state")
                        c[name] = case
                    if seed in old_seeds:
                        base = next(x for x in archived[key]["checks"] if (x["seed"], x["delay_ms"]) == (seed, ms))
                        if any(c[m] != base[m] for m in ("baseline", "linear", "lead", "predict")):
                            raise ValueError("Archived physical outcome did not reproduce")
                    if (
                        selected == RAW
                        and c["planned"] != c["baseline"]
                        or selected == ranked[0]
                        and c["planned"] != c["linear"]
                    ):
                        raise ValueError("Locked control replay disagrees with its paired comparator")
                    c["state"] = initial
                    checks.append(c)
            write(
                path,
                dict(
                    locked=lock_hash,
                    subject=row["subject"],
                    source=row["source"],
                    support=row["target_support"],
                    checks=checks,
                ),
            )
        item = read(path)
        if item["locked"] != lock_hash:
            raise ValueError("Scoring evidence is for different choices")
        results[key] = item
        write(output / "partial.json", dict(locked=lock_hash, results=results))
    write(
        output / "audit.json",
        dict(
            plan=plan_hash,
            locked=lock_hash,
            partial=digest(output / "partial.json"),
            gates={str(ms): retention(results, ms, groups) for ms in DELAYS},
            split="train",
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "queue-study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
