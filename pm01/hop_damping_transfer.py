"""Transfer a measured training hop across the two EDU SIM damping profiles with delayed state feedback."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from pm01.hop_stabilizer import BANDS, HopSimulation, state_error
from pm01.paths import SDK, digest, read, write


class DemonstratedHop:
    def __init__(self, model, leg_order, delay, source_kd, gain, compensate, synchronize):
        self.model = model
        self.legs = leg_order
        self.lag = delay // 20
        self.source_kd = source_kd
        self.gain = gain
        self.compensate = compensate
        self.synchronize = synchronize
        self.queue = deque(maxlen=self.lag)
        self.shift = None

    def at(self, obs, ref, t, data, sdk):
        if (
            self.shift is None
            and self.synchronize
            and t > 46
            and sdk.contacts[-1] & sdk.feet
            and not any(sdk.contacts[-4:-1])
        ):
            self.shift = int(np.clip(int(self.model["landing"]) + 1 - t, -4, 4))
        size = len(self.model["q"])
        i = np.clip(t + (self.shift or 0), 0, size - 1)
        target = self.model["target"][i].copy()
        if not t:
            self.queue.extend([data.qpos[sdk.q[self.legs]].copy()] * self.lag)
        x = state_error(sdk.m, self.model["q"][i], self.model["v"][i], data.qpos, data.qvel)
        waiting = [
            sent - (self.model["target"][j, self.legs] if j >= 0 else self.model["q"][0, sdk.q[self.legs]])
            for j, sent in zip(range(i - self.lag, i), self.queue, strict=True)
        ]
        du = -self.gain * (self.model["gains"][i] @ np.concatenate([x, *waiting]))
        target[self.legs] += du.clip(-0.22, 0.22)
        self.queue.append(target[self.legs].copy())
        if self.compensate:
            # These velocities belong to the fixed training demonstration. Use the interval
            # when the delayed position command will actually reach the SIM's motor loop.
            k = min(i + self.lag, size - 1)
            dq = 0.5 * (self.model["v"][k, sdk.dq] + self.model["v"][min(k + 1, size - 1), sdk.dq])
            target += np.clip((sdk.kd - self.source_kd) * dq / sdk.kp, -0.14, 0.14)
        return torch.from_numpy(((target - sdk.offset) / sdk.scale).clip(-20, 20))


def trials(task):
    ms, profile, strategy, seeds = task
    out = []
    for seed in seeds:
        if strategy is None:
            actor = sim.command(ms)
        else:
            source, gain, compensate, sync = strategy
            kd = sim.nominal if source == "nominal" else sim.nominal.clip(*sim.clamp)
            actor = DemonstratedHop(models[ms, source], sim.legs, ms, kd, gain, compensate, sync)
        r = sim.run(ms, profile, seed, actor)
        out.append(dict(seed=seed, delay_ms=ms, damping=profile, **r))
    return out


def run(a):
    global sim, models
    sim = HopSimulation(a.policy, a.model, a.sources)
    prior = read(a.local / "protocol.json")
    if (
        prior["command"] != digest(a.model / "command.npz")
        or prior["policy"] != digest(a.policy)
        or prior["simulator"] != digest(SDK / "assets/resource/pm01_edu.xml")
    ):
        raise ValueError("Local feedback was trained for a different controller or SIM")
    models = {}
    model_hashes = {}
    options = {}
    for ms, g in BANDS:
        path = a.local / f"feedback-{ms}-{g}.npz"
        if path.exists():
            report = read(path.with_suffix(".json"))
            if report["sha256"] != digest(path) or report["delay_ms"] != ms or report["damping"] != g:
                raise ValueError("Changed or incompatible local model")
            with np.load(path, allow_pickle=False) as z:
                models[ms, g] = dict(z)
            model_hashes[f"{ms}-{g}"] = report["sha256"]
    for ms, g in BANDS:
        src = g if (ms, g) in models else ("nominal" if g == "sdk" else "sdk")
        if (ms, src) not in models:
            raise ValueError(f"No successful training source for {ms} ms")
        options[ms, g] = [None, (src, 0.5, True, False), (src, 1.0, True, False), (src, 1.0, True, True)]
        if src != g:
            options[ms, g].append((src, 1.0, False, False))
    seeds = list(range(831580, 831588))
    held = {"validation_a": [302171, 302173, 302179, 302191], "validation_b": [406240, 406257, 406286, 406302]}
    a.output.mkdir(parents=True, exist_ok=False)
    write(
        a.output / "protocol.json",
        dict(
            local_models=model_hashes,
            base_policy=prior["policy"],
            sources=digest(a.sources),
            source_command=prior["command"],
            local_training=digest(a.local / "protocol.json"),
            selection_seeds=seeds,
            evaluation_seeds=held,
            code=digest(Path(__file__)),
            controller="Demonstration targets and local physical state feedback",
            criteria=(
                "Select on separate training starts per delay and damping. Require more strict completed landings "
                "than the discrete command. Evaluate fixed choices on two additional seed groups with the "
                "same termination conditions."
            ),
            independent_test_used=False,
        ),
    )
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool:
        tasks = [(ms, g, opt, seeds) for ms, g in BANDS for opt in options[ms, g]]
        scores = {}
        for (ms, g, opt, _), rows in zip(tasks, pool.map(trials, tasks), strict=True):
            scores.setdefault(f"{ms}-{g}", []).append(
                dict(
                    strategy=opt,
                    passed=sum(r["success"] and r["completed"] for r in rows),
                    mean_s=float(np.mean([r["survival_s"] for r in rows])),
                    cases=rows,
                )
            )
        write(a.output / "train.json", scores)
        selection = {}
        for k, s in scores.items():
            win = max(s, key=lambda r: (r["passed"], r["mean_s"]))
            selection[k] = win["strategy"] if win["passed"] > s[0]["passed"] else None
        write(a.output / "selection.json", selection)
        results = {}
        for group, starts in held.items():
            tasks = [(ms, g, None, starts) for ms, g in BANDS]
            baseline = list(pool.map(trials, tasks))
            candidate = baseline.copy()
            idx = [i for i, (ms, g) in enumerate(BANDS) if selection[f"{ms}-{g}"] is not None]
            changed = [(BANDS[i][0], BANDS[i][1], selection[f"{BANDS[i][0]}-{BANDS[i][1]}"], starts) for i in idx]
            for i, rows in zip(idx, pool.map(trials, changed), strict=True):
                candidate[i] = rows
            results[group] = {}
            for mode, batches in (("fixed", baseline), ("transferred", candidate)):
                values = sum(batches, [])
                results[group][mode] = dict(
                    cases=values, passed=sum(r["success"] and r["completed"] for r in values)
                )
            write(a.output / "evaluation-progress.json", results)
        write(a.output / "evaluation.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "model", "sources", "local", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.workers < 1:
        p.error("Positive CPU worker count required")
    run(a)
