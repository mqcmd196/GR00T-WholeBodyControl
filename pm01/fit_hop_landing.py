"""Learn a 40 ms SDK jump correction from measured flight, touchdown and standing rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from pm01.hop_stabilizer import HopSimulation
from pm01.hop_teacher import smooth
from pm01.paths import digest, read, write

# Sagittal joint offsets in radians at crouch, extension and landing, then two tilt gains.
LIMIT = np.array([0.20, 0.18, 0.18, 0.17, 0.22, 0.32, 0.20, 0.6, 0.65])


class LandingCommand:
    def __init__(self, base, parameters, sdk, *, resume_tracking=False):
        self.base = base
        self.parameters = parameters
        self.resume_tracking = resume_tracking
        self.touchdown = None
        self.air = 0
        self.landing = False
        self.groups = [
            np.array([i for i, k in enumerate(sdk.names) if name in k])
            for name in ("HIP_PITCH_", "KNEE_PITCH_", "ANKLE_PITCH_", "HIP_ROLL_")
        ]
        if any(len(ids) != 2 for ids in self.groups):
            raise ValueError("Expected bilateral EDU hip, knee and ankle joints")

    def at(self, obs, ref, t, data, sdk):
        if self.resume_tracking and t >= 80:
            # The simulator carries the same proprioceptive history and pending commands across this switch.
            return self.base.actor(obs).reshape(-1)
        out = self.base.at(obs, ref, t, data, sdk).numpy()
        if t < 11:
            return torch.from_numpy(out)
        contact = sdk.contacts[-1] & sdk.feet
        if t > 45 and not sdk.contacts[-1]:
            self.air += 1
        elif contact:
            if self.air >= 3 and self.touchdown is None:
                self.touchdown = t
            self.air = 0
        if self.air >= 3 and len(sdk.heights) >= 2:
            # Account for command transport before touchdown. Both heights are already measured.
            h = max(sdk.heights[-1], 0.0)
            v = (h - max(sdk.heights[-2], 0.0)) / 0.02
            ttd = (v + np.sqrt(v * v + 2 * 9.81 * h)) / 9.81
            if v < 0 and ttd <= 0.08:
                self.landing = True
        if self.touchdown is not None:
            self.landing = True
        squat = smooth((t - 11) / 22) * (1 - smooth((t - 42) / 10))
        thrust = smooth((t - 40) / 10) * (1 - smooth((t - 58) / 10))
        catch = float(self.landing) * (1.0 if self.touchdown is None else 1 - smooth((t - self.touchdown) / 32))
        p = self.parameters
        tilt_x = np.clip(data.xmat[sdk.base, 7], -0.45, 0.45)
        tilt_y = np.clip(-data.xmat[sdk.base, 6], -0.45, 0.45)
        delta = (
            squat * p[0] + thrust * p[2] + catch * (p[4] + p[7] * tilt_y),
            catch * p[5],
            squat * p[1] + thrust * p[3] + catch * p[6],
            catch * p[8] * tilt_x,
        )
        for ids, angle in zip(self.groups, delta, strict=True):
            out[ids] += np.clip(angle, -0.32, 0.32) / sdk.scale[ids]
        self.base.previous = out.clip(-20, 20)
        return torch.from_numpy(self.base.previous)


def load_selection(path, policy_hash, command_hash, source_hash):
    model = read(path)
    if (model["policy"], model["command"], model["sources"]) != (policy_hash, command_hash, source_hash):
        raise ValueError("Landing correction was trained with different inputs")
    parameters = np.asarray(model["parameters"], dtype=float)
    if parameters.shape != LIMIT.shape or not np.isfinite(parameters).all() or (abs(parameters) > LIMIT).any():
        raise ValueError("Invalid landing correction")
    return parameters


def episode(task):
    p, seed = task
    actor = sim.command(40)
    if p is not None:
        actor = LandingCommand(actor, p, sim.sdk)
    r = sim.run(40, "sdk", seed, actor)
    passed = r["completed"] and r["success"]
    score = (
        3 * passed
        + r["survival_s"] / 3.3
        + 0.18 * min(r["clearance_m"] / 0.035, 1.0)
        + 0.18 * r["feet_only_landing_and_hold"]
        + 0.12 * r["stable_end"]
    )
    return dict(seed=seed, passed=bool(passed), score=float(score), **r)


def results(pool, p, starts):
    rows = list(pool.map(episode, [(p, seed) for seed in starts]))
    return dict(
        cases=rows,
        passed=sum(r["passed"] for r in rows),
        n=len(rows),
        mean_s=float(np.mean([r["survival_s"] for r in rows])),
    )


def main(a):
    global sim
    sim = HopSimulation(a.policy, a.model, a.sources)
    if a.replay:
        parameters = load_selection(a.replay, digest(a.policy), digest(a.model / "command.npz"), digest(a.sources))
        if not a.seeds or len(set(a.seeds)) != len(a.seeds):
            raise ValueError("Supply distinct physical initial seeds")
        with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool:
            write(a.output, results(pool, parameters, a.seeds))
        return
    a.output.mkdir(exist_ok=False, parents=True)
    choose = list(range(535014, 535030))
    held = {
        "a": [319015, 319032, 319061, 319087, 319091, 319114, 319125, 319173],
        "b": [612860, 612877, 612889, 612910, 612923, 612947, 612955, 612972],
    }
    protocol = dict(
        policy=digest(a.policy),
        command=digest(a.model / "command.npz"),
        sources=digest(a.sources),
        generations=a.generations,
        code=digest(Path(__file__)),
        gain="sdk",
        delay_ms=40,
        train_starts=list(range(734010, 734042)),
        selection_starts=choose,
        evaluation_starts=held,
        criterion="Choose on training starts by strict completed jumps then survival. Compare with fixed command "
        "on two groups of previously unused simulation seeds. Keep the same takeoff, landing, "
        "tracking and last-second standing requirements.",
        independent_test_used=False,
    )
    write(a.output / "protocol.json", protocol)
    rng = np.random.default_rng(901742)
    mean = np.zeros(len(LIMIT))
    deviation = LIMIT * 0.45
    winner = mean.copy()
    history = []
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool:
        baseline = results(pool, None, choose)
        best = (baseline["passed"], baseline["mean_s"])
        for gen in range(1, a.generations + 1):
            draws = rng.normal(mean, deviation, (12, len(LIMIT))).clip(-LIMIT, LIMIT)
            draws[0] = winner
            draws[1] = mean
            starts = rng.choice(protocol["train_starts"], 6, replace=False)
            rollouts = list(pool.map(episode, [(x, int(seed)) for x in draws for seed in starts], chunksize=2))
            scores = np.array([r["score"] for r in rollouts]).reshape(len(draws), len(starts))
            quality = 0.3 * np.quantile(scores, 0.2, axis=1) + 0.7 * scores.mean(1)
            elite = draws[np.argsort(quality)[-4:]]
            mean = 0.2 * mean + 0.8 * elite.mean(0)
            deviation = np.maximum(0.07 * LIMIT, 0.3 * deviation + 0.7 * elite.std(0))
            if gen % 3 == 0 or gen == a.generations:
                candidate = draws[int(quality.argmax())]
                checked = results(pool, candidate, choose)
                grade = (checked["passed"], checked["mean_s"])
                if grade > best:
                    winner = candidate.copy()
                    best = grade
                history.append(dict(generation=gen, checked=checked, best=list(best), parameters=winner.tolist()))
                write(a.output / "milestones.json", history)
        fit = dict(
            policy=protocol["policy"],
            sources=protocol["sources"],
            command=protocol["command"],
            parameters=winner.tolist(),
            training_passed=best[0],
            training_n=len(choose),
        )
        write(a.output / "selection.json", fit)
        audit = {}
        for name, seeds in held.items():
            audit[name] = dict(parent=results(pool, None, seeds), candidate=results(pool, winner, seeds))
        write(a.output / "audit.json", audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "sources", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--generations", type=int, default=18)
    p.add_argument("--replay", type=Path, help="Replay a frozen fitted selection on new simulation seeds")
    p.add_argument("--seeds", type=int, nargs="+")
    a = p.parse_args()
    if min(a.workers, a.generations) < 1:
        p.error("Positive CPU worker count and number of generations required")
    main(a)
