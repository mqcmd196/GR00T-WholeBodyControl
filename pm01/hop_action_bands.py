"""Validate learned jump actions separately for each EDU damping and command-delay setting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pm01.hop_action_policy import PREFIX, ActionCorrection, fit, measured_state, rank
from pm01.hop_stabilizer import HopSimulation
from pm01.paths import digest, write


class Demonstration:
    def __init__(self, command, actor):
        self.command = command
        self.actor = actor
        self.inputs = []
        self.targets = []

    def at(self, obs, ref, t, data, sdk):
        action = self.command.at(obs, ref, t, data, sdk)
        if t < PREFIX:
            base = self.actor(obs).reshape(-1).numpy()
            self.inputs.append(measured_state(obs["actor_obs"].numpy().ravel(), base))
            self.targets.append(action.numpy() - base)
        return action


def collect(args):
    delay, damping, seed = args
    teacher = Demonstration(simulation.command(delay), simulation.actor)
    result = simulation.run(delay, damping, seed, teacher)
    if result["success"] and result["completed"]:
        return result, (np.arange(PREFIX), np.stack(teacher.inputs), np.stack(teacher.targets))
    return result, None


def rollout(args):
    delay, damping, seed, weights = args
    actor = ActionCorrection(weights, simulation.actor) if weights is not None else simulation.command(delay)
    return dict(seed=seed, **simulation.run(delay, damping, seed, actor))


def compare(a):
    global simulation
    simulation = HopSimulation(a.policy, a.model, a.sources)
    a.output.mkdir(parents=True, exist_ok=False)
    train = list(range(847118, 847182))
    panels = [list(range(817052, 817068)), list(range(882145, 882161))]
    bands = [(ms, gain) for ms in (0, 20, 40) for gain in ("sdk", "nominal") if (ms, gain) != (40, "sdk")]
    hashes = dict(policy=digest(a.policy), sources=digest(a.sources), command=digest(a.model / "command.npz"))
    write(
        a.output / "protocol.json",
        dict(
            **hashes,
            training_starts=train,
            validation=panels,
            bands=bands,
            prefix_ticks=PREFIX,
            independent_test_used=False,
            selection="Fit one student per band from the first 80 ticks of completed expert jumps. "
            "For each band separately require both validation cohorts to preserve the expert completion "
            "count and at least one to improve. Keep the previous 40 ms SDK correction separate.",
        ),
    )
    results = {}
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool:
        for delay, damping in bands:
            tag = f"{delay}-{damping}"
            episodes, examples = [], []
            for seed, (result, example) in zip(
                train, pool.map(collect, ((delay, damping, s) for s in train)), strict=True
            ):
                episodes.append(dict(seed=seed, **result))
                if example is not None:
                    examples.append(example)
            entry = dict(training=episodes, training_success=len(examples), training_frames=len(examples) * PREFIX)
            if len(examples) < 2:
                entry.update(eligible=False, reason="Too few demonstrated training starts")
            else:
                weights = fit(examples)
                path = a.output / f"{tag}.npz"
                np.savez_compressed(path, **weights, prefix=PREFIX, delay_ms=delay, damping=damping, **hashes)
                entry["sha256"] = digest(path)
                entry["validation"] = []
                for seeds in panels:
                    cases = {
                        name: list(pool.map(rollout, ((delay, damping, s, w) for s in seeds)))
                        for name, w in (("expert", None), ("student", weights))
                    }
                    entry["validation"].append(dict(cases=cases, scores={k: rank(v) for k, v in cases.items()}))
                delta = [g["scores"]["student"][0] - g["scores"]["expert"][0] for g in entry["validation"]]
                entry["eligible"] = min(delta) >= 0 and max(delta) > 0
            results[tag] = entry
            write(a.output / "milestones.json", results)
    write(a.output / "audit.json", dict(bands=results, eligible=[k for k, v in results.items() if v["eligible"]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("policy", "model", "sources", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Positive CPU worker count required")
    compare(args)
