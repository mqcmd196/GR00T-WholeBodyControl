"""Distill a discrete jump into a phase-dependent action correction on the existing SONIC actor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from pm01.fit_hop_landing import LandingCommand, load_selection
from pm01.hop_stabilizer import HopSimulation
from pm01.paths import digest, read, write

PREFIX = 80
BLOCK = 10


def measured_state(prop, action):
    # These offsets follow SDKWalk.observations: ten samples of omega, q, dq, previous action and gravity.
    return np.concatenate((prop[27:30], prop[246:270], prop[486:510], prop[702:750], prop[777:780], action))


class ActionCorrection:
    def __init__(self, weights, actor):
        self.weights = weights
        self.actor = actor

    def at(self, obs, ref, t, data, sdk):
        action = self.actor(obs).reshape(-1)
        if t >= PREFIX:
            return action
        return torch.from_numpy(
            self.correct(t, measured_state(obs["actor_obs"].numpy().ravel(), action.numpy()), action.numpy())
        )

    def correct(self, t, state, base):
        w = self.weights
        x = (state - w["state"][t]) / w["scale"][t // BLOCK]
        return (base + w["offset"][t] + x.clip(-6, 6) @ w["gain"][t // BLOCK]).clip(-20, 20).astype("f")

    @staticmethod
    def read(path, policy_hash, sources_hash, command_hash):
        with np.load(path, allow_pickle=False) as z:
            delay = int(z["delay_ms"])
            damping = str(z["damping"]) if "damping" in z else ("sdk" if delay == 40 else "")
            if (
                str(z["policy"]) != policy_hash
                or int(z["prefix"]) != PREFIX
                or delay not in (0, 20, 40)
                or damping not in ("nominal", "sdk")
            ):
                raise ValueError("Discrete jump correction requires its matching SONIC policy and EDU timing")
            if str(z["sources"]) != sources_hash or str(z["command"]) != command_hash:
                raise ValueError("The discrete jump correction requires its original training references")
            values = {k: z[k] for k in ("state", "scale", "offset", "gain")}
        shapes = dict(state=(80, 126), scale=(8, 126), offset=(80, 24), gain=(8, 126, 24))
        if any(
            values[k].shape != shape or not np.isfinite(values[k]).all() for k, shape in shapes.items()
        ) or np.any(values["scale"] <= 0):
            raise ValueError("Invalid jump action correction")
        return (delay, damping), values


def fit(rows):
    ticks = np.concatenate([r[0] for r in rows])
    states = np.concatenate([r[1] for r in rows])
    targets = np.concatenate([r[2] for r in rows])
    if not np.array_equal(np.unique(ticks), np.arange(PREFIX)):
        raise ValueError("Training must cover every tick through initial contact")
    means = np.stack([states[ticks == t].mean(axis=0) for t in range(PREFIX)])
    offsets = np.stack([targets[ticks == t].mean(axis=0) for t in range(PREFIX)])
    gains, scales = [], []
    for b in range(PREFIX // BLOCK):
        used = ticks // BLOCK == b
        x = (states[used] - means[ticks[used]]).astype(float)
        y = targets[used] - offsets[ticks[used]]
        scale = np.maximum(0.03, np.sqrt((x * x).mean(axis=0)))
        x = (x / scale).clip(-6, 6)
        gram = x.T @ x
        gram.flat[:: len(gram) + 1] += max(8.0, 0.03 * len(x))
        gains.append(np.linalg.solve(gram, x.T @ y))
        scales.append(scale)
    return {
        k: np.asarray(v, dtype="f") for k, v in dict(state=means, offset=offsets, gain=gains, scale=scales).items()
    }


class LabelRollout:
    def __init__(self, weights, share):
        self.learner = ActionCorrection(weights, sim.actor) if weights is not None else None
        self.share = share
        self.teacher = LandingCommand(sim.command(40), parameters, sim.sdk, resume_tracking=True)
        self.rows = []

    def at(self, obs, ref, t, data, sdk):
        base = sim.actor(obs).reshape(-1).numpy()
        if t >= PREFIX:
            return torch.from_numpy(base)
        label = self.teacher.at(obs, ref, t, data, sdk).numpy()
        x = measured_state(obs["actor_obs"].numpy().ravel(), base)
        self.rows.append((t, x, label - base))
        action = label
        if self.learner:
            action = (1 - self.share) * label + self.share * self.learner.correct(t, x, base)
        self.teacher.base.previous = action.copy()
        return torch.from_numpy(action)


def collect(task):
    seed, weights, share = task
    ctrl = LabelRollout(weights, share)
    result = sim.run(40, "sdk", seed, ctrl)
    rows = tuple(map(np.stack, zip(*ctrl.rows, strict=True)))
    return seed, result, rows


def evaluate(task):
    seed, mode, weights = task
    if mode == "teacher":
        ctrl = LandingCommand(sim.command(40), parameters, sim.sdk, resume_tracking=True)
    elif mode == "sonic":
        ctrl = sim.actor
    else:
        ctrl = ActionCorrection(weights, sim.actor)
    return dict(seed=seed, **sim.run(40, "sdk", seed, ctrl))


def rank(rows):
    return (
        sum(r["completed"] and r["success"] for r in rows),
        sum(r["consecutive_flight_ticks"] >= 3 and r["feet_only_landing_and_hold"] for r in rows),
        float(np.mean([r["survival_s"] for r in rows])),
        float(np.mean([r["clearance_m"] for r in rows])),
    )


def train(a):
    global sim, parameters
    sim = HopSimulation(a.policy, a.model, a.sources)
    parameters = load_selection(a.landing, digest(a.policy), digest(a.model / "command.npz"), digest(a.sources))
    a.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        initial=tuple(range(713500, 713628)),
        aggregation=[tuple(range(703120, 703168)), tuple(range(718050, 718098))],
        selection=tuple(range(727500, 727532)),
        panels=[tuple(range(796100, 796116)), tuple(range(837610, 837626))],
        prefix=PREFIX,
        policy=digest(a.policy),
        command=digest(a.model / "command.npz"),
        sources=digest(a.sources),
        landing=digest(a.landing),
        independent_test_used=False,
        criteria=(
            "Fit successful training demonstrations and aggregate corrective labels on mixed/student states. "
            "Rank on strict jumps, flight with a feet-only landing, survival and clearance on training starts. "
            "Require improvement over unaided SONIC and at least the teacher count on both validation cohorts."
        ),
    )
    write(a.output / "protocol.json", protocol)
    registry = read(a.demos / "manifest.json")
    if (
        registry["split"] != "train"
        or registry["selection"] != protocol["landing"]
        or any(registry[key] != protocol[key] for key in ("policy", "command", "sources"))
        or (registry["fps"], registry["delay_ms"], registry["damping"]) != (50, 40, "sdk")
    ):
        raise ValueError("Expected the verified 40 ms training demonstrations for this policy")
    reserved = set(protocol["initial"]) | set(protocol["selection"])
    for group in (*protocol["aggregation"], *protocol["panels"]):
        reserved.update(group)
    starts = registry["starts"]
    if (
        len(set(starts)) != len(starts)
        or reserved.intersection(starts)
        or [r["seed"] for r in registry["rows"]] != starts
    ):
        raise ValueError("Demonstration starts must be unique to the demonstration set")
    data = []
    for row in registry["rows"]:
        if "trace" not in row:
            continue
        f = a.demos / row["trace"]
        if digest(f) != row["trace_sha256"] or not row["physical"]["success"] or not row["physical"]["completed"]:
            raise ValueError("Invalid training demonstration")
        with np.load(f, allow_pickle=False) as z, torch.inference_mode():
            batch = {k: torch.from_numpy(z[k][:PREFIX]).unsqueeze(1) for k in ("tokenizer", "actor_obs")}
            base = sim.actor(batch).numpy().reshape(-1, 24)
            data.append(
                (
                    np.arange(PREFIX),
                    np.stack([measured_state(x, u) for x, u in zip(z["actor_obs"][:PREFIX], base, strict=True)]),
                    z["action"][:PREFIX] - base,
                )
            )
    candidates = []
    history = []
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool:
        for i, (seeds, share) in enumerate(
            [(protocol["initial"], 0.0), *zip(protocol["aggregation"], (0.5, 1.0), strict=True)]
        ):
            prior = candidates[-1] if candidates else None
            episodes = []
            used = 0
            for seed, result, rows in pool.map(collect, ((s, prior, share) for s in seeds), chunksize=3):
                keep = i > 0 or (result["completed"] and result["success"])
                episodes.append(dict(seed=seed, used=keep, frames=len(rows[0]), physical=result))
                if keep:
                    data.append(rows)
                    used += len(rows[0])
            weights = fit(data)
            dest = a.output / f"stage-{i}.npz"
            np.savez_compressed(
                dest,
                **weights,
                prefix=PREFIX,
                delay_ms=40,
                damping="sdk",
                policy=protocol["policy"],
                sources=registry["sources"],
                command=registry["command"],
            )
            _, weights = ActionCorrection.read(dest, protocol["policy"], registry["sources"], registry["command"])
            selected = list(pool.map(evaluate, ((s, "student", weights) for s in protocol["selection"])))
            candidates.append(weights)
            history.append(
                dict(
                    stage=i,
                    experience=episodes,
                    added_frames=used,
                    total_frames=sum(len(z[0]) for z in data),
                    training_selection=selected,
                    score=rank(selected),
                    sha256=digest(dest),
                )
            )
            write(a.output / "milestones.json", history)
        best = max(range(len(history)), key=lambda j: history[j]["score"])
        write(
            a.output / "selection.json",
            dict(stage=best, sha256=history[best]["sha256"], training=history[best]["score"]),
        )
        panels = []
        for seeds in protocol["panels"]:
            rows = {
                mode: list(pool.map(evaluate, ((s, mode, candidates[best]) for s in seeds)))
                for mode in ("sonic", "teacher", "student")
            }
            panels.append(dict(cases=rows, summary={k: rank(v) for k, v in rows.items()}))
    eligible = all(
        v["summary"]["student"][0] > v["summary"]["sonic"][0]
        and v["summary"]["student"][0] >= v["summary"]["teacher"][0]
        for v in panels
    )
    write(a.output / "audit.json", dict(stage=best, eligible=eligible, panels=panels, independent_test_used=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "model", "sources", "landing", "demos", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.workers < 1:
        p.error("Positive worker count required")
    train(a)
