"""Replay the installed jump and knee commands, changing only the actor after handoff.

Supply a JSON plan with inputs[name] = {"path": ..., "sha256": ...}. The inputs
are the installed suite_manifest, ordinary controller, replacement controller,
knee controller, walking bank, jump_seeds, jump_reference (jump trials),
knee_plan (validation panel), knee_reference (paired walk report), and
knee_replay (the relocated knee subset). Run with the installed PM01_WORK.
"""

import argparse
from collections import deque
import hashlib
from pathlib import Path

from pm01 import sim_suite
from pm01.paths import CONFIG, SDK, WORK, digest, read, write

DRIVES = [(ms, gain) for ms in (0, 20, 40) for gain in ("sdk", "nominal")]
KNEE_SEEDS = (0, 271946, 841175, 841176)
ACTORS = ("ordinary", "replacement")


def inputs(plan):
    paths = {name: Path(row["path"]) for name, row in plan["inputs"].items()}
    if any(digest(path) != plan["inputs"][name]["sha256"] for name, path in paths.items()):
        raise ValueError("Changed handoff regression inputs")
    manifest = sim_suite.verify(WORK)
    installed = dict(
        suite_manifest=WORK / "manifest.json",
        ordinary=WORK / manifest["ordinary"],
        knee=WORK / manifest["knee_rise"],
        bank=WORK / "references/walking.npz",
        jump_seeds=CONFIG / "sim-jump-validation.json",
    )
    if SDK != WORK / sim_suite.SDK or any(digest(paths[k]) != digest(p) for k, p in installed.items()):
        raise ValueError("Use the installed SDK, controllers, walking bank and fixed jump settings")
    if digest(paths["replacement"]) == digest(paths["ordinary"]):
        raise ValueError("Expected a different ordinary actor for the second arm")
    return paths


def key(row):
    return row.get("clip"), row["seed"], row["delay_ms"], row["damping"]


def index(rows, expected):
    out = {key(r): r for r in rows}
    if len(out) != len(rows) or out.keys() != expected:
        raise ValueError("Missing, extra or duplicate conditions")
    return out


def references(paths):
    from pm01.sim_jump import summarize

    jump = read(paths["jump_reference"])
    protocol = read(paths["jump_seeds"])
    knee = read(paths["knee_reference"])
    panel = read(paths["knee_plan"])["motions"]
    if (
        jump["standing_controller"] != digest(paths["ordinary"])
        or not summarize(jump["cases"], protocol)["matches_recorded_jumps"]
        or jump["balance"] is not None
        or knee["sonic"] != jump["standing_controller"]
        or knee["rise_sonic"] != digest(paths["knee"])
        or knee["walking_bank_sha256"] != digest(paths["bank"])
        or knee["plan"] != digest(paths["knee_plan"])
        or knee["hold_ticks"] != 100
        or knee["start_frames"] != [0]
        or knee["split"] != "validation"
        or any(r["split"] != "validation" for r in panel)
        or len({r["subject"] for r in panel}) != 4
        or len({r["key"] for r in panel}) != len(panel)
        or len(panel) != 6
    ):
        raise ValueError("Expected the frozen jump and knee validation reports")
    jumps = index(jump["cases"], {(None, s, ms, d) for s in protocol["seeds"] for ms, d in DRIVES})
    knees = index(
        [r for r in knee["cases"] if r["controller"] == "student_handoff"],
        {(r["key"], s, ms, d) for r in panel for s in KNEE_SEEDS for ms, d in DRIVES},
    )
    subset = index(read(paths["knee_replay"]), {(panel[0]["key"], 0, ms, d) for ms, d in DRIVES})
    if any(knees[k] != v for k, v in subset.items()) or any(r["start_frame"] != 0 for r in knees.values()):
        raise ValueError("Changed knee start or relocated replay")
    return jumps, knees, subset


class Tail:
    """Audit the first observation and number of actual post-command actor calls."""

    def __init__(self, actor):
        self.actor = actor
        self.observations = deque()

    def __call__(self, obs):
        packet = hashlib.sha256()
        for name in sorted(obs):
            packet.update(name.encode())
            packet.update(obs[name].numpy().tobytes())
        self.observations.append(packet.hexdigest())
        return self.actor(obs)

    def attach(self, row, ticks):
        if not 0 <= ticks <= len(self.observations):
            raise ValueError("Unexpected number of ordinary actor calls")
        row["ordinary_ticks"] = ticks
        row["handoff_obs_sha256"] = self.observations[0] if ticks else None
        for _ in range(ticks):
            self.observations.popleft()


def jumps(paths, sim, tails, expected):
    from pm01.evaluate import stand_pose
    from pm01.hop_action_policy import ActionCorrection
    from pm01.sim_jump import LoadedHopStart, jump_and_hold

    folder = WORK / "references/contact-hop"
    report = read(paths["jump_reference"])
    weights, hashes = {}, {}
    for path in sorted(folder.glob("action-*.npz")):
        drive, correction = ActionCorrection.read(
            path, report["standing_controller"], digest(folder / "sources.json"), report["command"]
        )
        weights[drive] = correction
        hashes[f"{drive[0]}-{drive[1]}"] = digest(path)
    if (
        weights.keys() != set(DRIVES) - {(20, "sdk")}
        or hashes != report["action_policy_sha256_by_band"]
        or digest(folder / "command.npz") != report["command"]
    ):
        raise ValueError("Expected the installed five jump corrections and original 20 ms SDK command")
    sdk = LoadedHopStart(sim.cfg, stand_pose(sim.sdk.names))
    results = {name: [] for name in tails}
    for _, seed, ms, damping in expected:
        sdk.seed = seed
        sdk.kd = sim.nominal if damping == "nominal" else sim.nominal.clip(*sim.clamp)
        for name, tail in tails.items():
            # The jump correction depends on the installed actor even after the
            # correction prefix ends. Only the 100 additional ticks use tail.
            drive = ms, damping
            command = ActionCorrection(weights[drive], sim.actor) if drive in weights else sim.command(ms)
            row = dict(
                seed=seed,
                delay_ms=ms,
                damping=damping,
                **jump_and_hold(sdk, sim.cfg, command, tail, sim.refs[str(ms)], ms // 20),
            )
            tail.attach(row, row["hold"]["ticks"])
            results[name].append(row)
    return results


def knees(paths, cfg, tails):
    from pm01.floor_stand_handoff import load_floor_references, stationary_cases
    from pm01.modalities import load_actor

    refs = load_floor_references(cfg, read(paths["knee_plan"])["motions"])
    rise = load_actor(paths["knee"])
    actors = {name: (rise, tail) for name, tail in tails.items()}
    results = {name: [] for name in tails}
    for group in stationary_cases(cfg, refs, actors, KNEE_SEEDS, [0], walking_bank=paths["bank"]):
        for row in group:
            name = row["controller"]
            row["controller"] = "student_handoff"
            switch = row["switch_tick"]
            ticks = round(row["survival_s"] * 50) - switch if switch is not None else 0
            tails[name].attach(row, ticks)
            results[name].append(row)
        if any(tail.observations for tail in tails.values()):
            raise ValueError("Unaccounted post-knee actor calls")
        print("Compared", group[0]["clip"], len(group), "trials", flush=True)
    return results


def outcomes(r):
    if "clip" in r:
        return {
            k: r[k] for k in ("source_recovered", "strict_hold", "walk_commanded", "walk_completed", "walk_passed")
        }
    flight = r["clearance_m"] >= 0.035 and r["consecutive_flight_ticks"] >= 3
    return dict(
        flight=flight,
        landing=flight and r["landed"],
        jump=r["success"] and r["completed"],
        handoff=r["completed"],
        held=r["hold"]["passed"],
        jump_and_hold=r["jump_and_hold"],
    )


def compare(reference, results, subset=None):
    before, after = [index(results[name], reference.keys()) for name in ACTORS]
    for k, old in before.items():
        if any(old[field] != value for field, value in reference[k].items()):
            raise ValueError(f"Installed controller did not reproduce recorded trial {k}")
        fixed = (
            (
                "floor_start",
                "early_peak_nonfoot_load_n",
                "source_ticks",
                "start_frame",
                "source_recovered",
                "switch_tick",
                "accepted_bridge",
                "planned_forward_m",
            )
            if "clip" in old
            else (
                "completed",
                "success",
                "frames",
                "clearance_m",
                "landed",
                "consecutive_flight_ticks",
                "first_failure",
            )
        )
        new = after[k]
        if any(old[f] != new[f] for f in (*fixed, "handoff_obs_sha256")) or (
            not old["ordinary_ticks"] and old != new
        ):
            raise ValueError(f"Different specialized phase or handoff observation at {k}")
    old_scores = {k: outcomes(r) for k, r in before.items()}
    new_scores = {k: outcomes(r) for k, r in after.items()}

    def counts(keys):
        metrics = {}
        for field in next(iter(old_scores.values())):
            metrics[field] = dict(
                before=sum(old_scores[k][field] for k in keys),
                after=sum(new_scores[k][field] for k in keys),
                gained=sum(new_scores[k][field] and not old_scores[k][field] for k in keys),
                lost=sum(old_scores[k][field] and not new_scores[k][field] for k in keys),
            )
        return dict(trials=len(keys), **metrics)

    summary = dict(
        matched_controls=len(reference),
        matched_handoffs=sum(bool(r["ordinary_ticks"]) for r in before.values()),
        ordinary_ticks={n: sum(r["ordinary_ticks"] for r in results[n]) for n in ACTORS},
        total=counts(before),
        by_drive={f"{ms}-{d}": counts([k for k in before if k[2:] == (ms, d)]) for ms, d in DRIVES},
        changed=[
            dict(clip=k[0], seed=k[1], delay_ms=k[2], damping=k[3], before=old_scores[k], after=new_scores[k])
            for k in before
            if old_scores[k] != new_scores[k]
        ],
    )
    if subset is not None:
        summary.update(
            relocated_subset=counts(subset),
            by_clip={c: counts([k for k in before if k[0] == c]) for c in sorted({k[0] for k in before})},
            by_seed={s: counts([k for k in before if k[1] == s]) for s in KNEE_SEEDS},
        )
    return summary


def run(plan_path, output):
    import torch

    from pm01.hop_stabilizer import HopSimulation
    from pm01.modalities import load_actor

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    plan = read(plan_path)
    paths = inputs(plan)
    jump_reference, knee_reference, subset = references(paths)
    report = dict(
        plan_sha256=digest(plan_path),
        sha256={k: digest(p) for k, p in paths.items()},
        simulation_only=True,
        independent_test=False,
        new_people=False,
        training=False,
        gpu_seconds=0,
    )
    folder = WORK / "references/contact-hop"
    with torch.inference_mode():
        sim = HopSimulation(paths["ordinary"], folder, folder / "sources.json")
        tails = dict(ordinary=Tail(sim.actor), replacement=Tail(load_actor(paths["replacement"])))
        for label, ref, test in (
            ("jump", jump_reference, lambda: jumps(paths, sim, tails, jump_reference)),
            ("knee", knee_reference, lambda: knees(paths, sim.cfg, tails)),
        ):
            rows = test()
            write(output / f"{label}.json", rows)
            if any(t.observations for t in tails.values()):
                raise ValueError(f"Unaccounted post-{label} actor calls")
            report[label] = compare(ref, rows, subset if label == "knee" else None)
            print(label, report[label]["total"], flush=True)
    inputs(plan)
    if digest(plan_path) != report["plan_sha256"]:
        raise ValueError("Plan changed during evaluation")
    report["lost_success"] = any(
        item["lost"]
        for label in ("jump", "knee")
        for item in report[label]["total"].values()
        if isinstance(item, dict)
    )
    report["outputs"] = {f: digest(output / f) for f in ("jump.json", "knee.json")}
    write(output / "comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.plan, args.output)
