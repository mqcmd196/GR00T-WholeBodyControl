"""Collect strict SDK jump demonstrations with state, applied-command delay and training labels."""

import argparse
from pathlib import Path

import joblib
import numpy as np

from pm01 import native_references
from pm01.contact_projection import project
from pm01.fit_hop_landing import LandingCommand, load_selection
from pm01.hop_stabilizer import HopSimulation
from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


class RecordActions:
    def __init__(self, teacher):
        self.teacher = teacher
        self.poses = []
        self.inputs = {"actor_obs": [], "tokenizer": []}
        self.actions = []

    def at(self, obs, ref, t, data, sdk):
        self.poses.append(data.qpos.copy())
        for key, values in self.inputs.items():
            values.append(obs[key].numpy().reshape(-1).copy())
        action = self.teacher.at(obs, ref, t, data, sdk)
        self.actions.append(action.numpy().reshape(-1).clip(-20, 20))
        return action


def collect(a):
    sim = HopSimulation(a.policy, a.model, a.sources)
    parameters = load_selection(a.selection, digest(a.policy), digest(a.model / "command.npz"), digest(a.sources))
    protocol = read(a.fit_protocol)
    seeds = set(protocol["selection_starts"]) | set(protocol["train_starts"])
    for group in protocol["evaluation_starts"].values():
        seeds.update(group)
    starts = range(a.first_seed, a.first_seed + a.count)
    if a.count < 1 or a.first_seed < 0 or seeds.intersection(starts):
        raise ValueError("Use new training starts outside the fit and evaluation groups")
    for name in ("policy", "command", "sources"):
        if protocol[name] != read(a.selection)[name]:
            raise ValueError("Fit protocol and selection do not match")
    native_references.audit = geometry = MotionAudit()
    a.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        policy=digest(a.policy),
        sources=digest(a.sources),
        command=digest(a.model / "command.npz"),
        selection=digest(a.selection),
        split="train",
        fps=50,
        delay_ms=40,
        damping="sdk",
        joint_names=list(sim.sdk.names),
        starts=list(starts),
        rows=[],
    )
    write(a.output / "protocol.json", report)
    for seed in starts:
        recorder = RecordActions(LandingCommand(sim.command(40), parameters, sim.sdk))
        outcome = sim.run(40, "sdk", seed, recorder)
        row = dict(seed=seed, physical=outcome)
        report["rows"].append(row)
        if not outcome["success"] or not outcome["completed"]:
            continue
        q = np.stack(recorder.poses)
        n = outcome["frames"]
        arrays = {k: np.stack(v) for k, v in recorder.inputs.items()}
        arrays.update(qpos=q, action=np.stack(recorder.actions))
        sizes = dict(actor_obs=780, tokenizer=631, action=24, qpos=31)
        if any(value.shape != (n, sizes[k]) or not np.isfinite(value).all() for k, value in arrays.items()):
            raise ValueError("Invalid action labels or tracking observations")
        trace = a.output / f"train-{seed}.npz"
        np.savez_compressed(trace, **arrays)
        row.update(trace=trace.name, trace_sha256=digest(trace))
        motion, row["conversion"] = native_references.convert(q, sim.sdk.m, True)
        quality = row["initial_geometry"] = geometry.check(motion)
        if not quality["accepted"]:
            motion, row["projection"] = project(motion, geometry)
            quality = row["projection"]["geometry"]
        if quality["accepted"]:
            path = trace.with_suffix(".pkl")
            joblib.dump(motion, path)
            row.update(reference=path.name, reference_sha256=digest(path))
    report["physical_successes"] = sum("trace" in r for r in report["rows"])
    report["references"] = sum("reference" in r for r in report["rows"])
    report["action_frames"] = sum(r["physical"]["frames"] for r in report["rows"] if "trace" in r)
    write(a.output / "manifest.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "sources", "model", "selection", "fit-protocol", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--first-seed", required=True, type=int)
    parser.add_argument("--count", required=True, type=int)
    collect(parser.parse_args())
