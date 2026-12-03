"""Stabilize a measured hop in the EDU simulator using its local, delayed dynamics."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import SDKWalk, build_references, settings, simulate, stand_pose
from pm01.hop_command import Command
from pm01.hop_replay import HopStart
from pm01.hop_teacher import evaluate_jump
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance, standing_reference


class HopSimulation:
    def __init__(self, policy, model, sources):
        torch.set_num_threads(1)
        self.cfg = settings()
        self.sdk = HopStart(self.cfg, stand_pose(SDKWalk(self.cfg).names))
        self.stand = standing_reference(self.sdk)
        self.actor = load_actor(policy)
        self.nominal = self.sdk.kd.copy()
        self.clamp = OmegaConf.load(
            SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
        ).joint_override_converter_param.damping_clamp
        study = read(model / "fit.json")
        if (
            digest(policy) != study["standing_controller"]
            or digest(sources) != study["sources"]
            or digest(model / "command.npz") != study["command"]
        ):
            raise ValueError("The standing controller and jump command must match the demonstration registry")
        with np.load(model / "command.npz", allow_pickle=False) as bank:
            self.bank = dict(bank)
        motions = {}
        for band in read(sources)["bands"]:
            f = sources.parent / band["reference"]
            if band["split"] != "train" or digest(f) != band["sha256"]:
                raise ValueError("Expected an unchanged training reference")
            motions[str(band["delay_ms"])] = joblib.load(f)
        with tempfile.TemporaryDirectory() as tmp:
            self.refs = build_references(self.cfg, Path(tmp), motions)
        self.legs = np.array(
            [i for i, n in enumerate(self.sdk.names) if any(s in n for s in ("HIP_", "KNEE_", "ANKLE_"))]
        )
        if self.legs.shape != (12,):
            raise ValueError("Expected the twelve named EDU leg joints")

    def command(self, delay):
        return Command(self.actor, self.stand, self.bank, delay)

    @torch.inference_mode()
    def run(self, delay, damping, seed, controller):
        self.sdk.seed = seed
        self.sdk.kd = self.nominal if damping == "nominal" else self.nominal.clip(*self.clamp)
        ref = self.refs[str(delay)]
        result = simulate(self.sdk, self.cfg, controller, ref, delay // 20)
        result.pop("velocity_xy_m_s")
        result.update(
            evaluate_jump(
                self.sdk.heights,
                self.sdk.contacts,
                self.sdk.posture,
                self.sdk.feet,
                expected_frames=len(ref["future"]),
            )
        )
        return result


STATE = mujoco.mjtState.mjSTATE_INTEGRATION


class Capture:
    def __init__(self, command):
        self.command = command
        self.states = []
        self.positions = []
        self.velocities = []
        self.actions = []

    def at(self, obs, ref, t, data, sdk):
        state = np.empty(mujoco.mj_stateSize(sdk.m, STATE))
        mujoco.mj_getState(sdk.m, data, state, STATE)
        self.states.append(state)
        self.positions.append(data.qpos.copy())
        self.velocities.append(data.qvel.copy())
        action = self.command.at(obs, ref, t, data, sdk)
        self.actions.append(action.numpy().copy().clip(-20, 20))
        return action


def collect(task):
    delay, damping, directory, starts = task
    rows = []
    for i in range(starts):
        seed = 942700 + i
        recorder = Capture(sim.command(delay))
        outcome = sim.run(delay, damping, seed, recorder)
        rows.append(dict(seed=seed, **outcome))
        if outcome["completed"] and outcome["success"]:
            contacts = sim.sdk.contacts
            landing = next(
                t for t in range(46, len(contacts)) if contacts[t] & sim.sdk.feet and not any(contacts[t - 3 : t])
            )
            path = directory / f"source-{delay}-{damping}.npz"
            np.savez(
                path,
                states=recorder.states,
                q=recorder.positions,
                v=recorder.velocities,
                u=recorder.actions,
                landing=landing,
                seed=seed,
            )
            break
    write(
        directory / f"collection-{delay}-{damping}.json",
        dict(cases=rows, fitted=bool(rows[-1]["success"] and rows[-1]["completed"])),
    )
    return len(rows)


def state_error(model, q0, v0, q, v):
    pos = np.empty(model.nv)
    mujoco.mj_differentiatePos(model, pos, 1.0, q0, q)
    return np.concatenate((pos, v - v0))


def linearize(sdk, state, action, legs):
    m = sdk.m
    nv = m.nv
    xdim = 2 * nv
    data = mujoco.MjData(m)
    mujoco.mj_setState(m, data, state, STATE)
    mujoco.mj_forward(m, data)
    initial = np.empty(mujoco.mj_stateSize(m, STATE))
    mujoco.mj_getState(m, data, initial, STATE)
    advance(sdk, data, action, deque())
    q1, v1 = data.qpos.copy(), data.qvel.copy()
    jac = np.empty((xdim, xdim + len(legs)))
    tangent = np.zeros(nv)
    for j in range(xdim + len(legs)):
        h = 0.002 if nv <= j < xdim else 0.0002
        sides = []
        for sign in (-1, 1):
            mujoco.mj_setState(m, data, initial, STATE)
            cmd = action
            if j < nv:
                tangent[j] = sign * h
                mujoco.mj_integratePos(m, data.qpos, tangent, 1.0)
                tangent[j] = 0
            elif j < xdim:
                data.qvel[j - nv] += sign * h
            else:
                cmd = action.copy()
                leg = legs[j - xdim]
                cmd[leg] += sign * h / sdk.scale[leg]
            mujoco.mj_forward(m, data)
            advance(sdk, data, cmd, deque())
            sides.append(state_error(m, q1, v1, data.qpos, data.qvel))
        jac[:, j] = (sides[1] - sides[0]) / (2 * h)
    return jac[:, :xdim], jac[:, xdim:], q1, v1


def fit_band(task):
    delay, damping, directory = task
    source = directory / f"source-{delay}-{damping}.npz"
    if not source.exists():
        return
    with np.load(source, allow_pickle=False) as z:
        states, q, v, u = (z[k] for k in ("states", "q", "v", "u"))
        landing = int(z["landing"])
    sdk = sim.sdk
    sdk.kd = sim.nominal if damping == "nominal" else sim.nominal.clip(*sim.clamp)
    nx, nu, lag = 2 * sdk.m.nv, len(sim.legs), delay // 20
    weights = np.r_[
        [35, 35, 180, 260, 260, 50],
        np.full(sdk.m.nv - 6, 6.0),
        [5, 5, 8, 4, 4, 1],
        np.full(sdk.m.nv - 6, 0.15),
        np.full(lag * nu, 0.03),
    ]
    cost = np.diag(weights)
    control_cost = 4 * np.eye(nu)
    value = 8 * cost
    gains = np.zeros((len(q), nu, len(value)))
    targets = u * sdk.scale + sdk.offset
    initial = q[0, sdk.q]
    max_error = 0.0
    for t in range(len(q) - 1, -1, -1):
        applied = (initial - sdk.offset) / sdk.scale if t < lag else u[t - lag].astype(float)
        a, b, q1, v1 = linearize(sdk, states[t], applied, sim.legs)
        if t + 1 < len(q):
            max_error = max(max_error, float(np.max(np.abs(state_error(sdk.m, q[t + 1], v[t + 1], q1, v1)))))
        aa = np.zeros_like(cost)
        bb = np.zeros((len(value), nu))
        aa[:nx, :nx] = a
        if lag:
            aa[:nx, nx : nx + nu] = b
            aa[nx:-nu, nx + nu :] = np.eye((lag - 1) * nu)
            bb[-nu:] = np.eye(nu)
        else:
            bb[:nx] = b
        bt = bb.T @ value
        gains[t] = np.linalg.solve(control_cost + bt @ bb, bt @ aa)
        closed = aa - bb @ gains[t]
        value = cost + gains[t].T @ control_cost @ gains[t] + closed.T @ value @ closed
        value = (value + value.T) * 0.5
    if not np.isfinite(gains).all() or max_error > 0.02:
        raise ValueError(f"Invalid local model or command replay in {delay} ms {damping}: {max_error}")
    path = directory / f"feedback-{delay}-{damping}.npz"
    np.savez_compressed(path, gains=gains, q=q, v=v, target=targets, landing=landing)
    write(
        path.with_suffix(".json"),
        dict(
            source=digest(source),
            sha256=digest(path),
            max_replay_error=max_error,
            delay_ms=delay,
            damping=damping,
            frames=len(q),
        ),
    )


class StabilizedHop:
    def __init__(self, base, model, legs, lag, strength, synchronize=True):
        self.base = base
        self.model = model
        self.legs = legs
        self.lag = lag
        self.strength = strength
        self.synchronize = synchronize
        self.shift = None
        self.sent = deque(maxlen=lag)

    def at(self, obs, ref, t, data, sdk):
        nominal = self.base.at(obs, ref, t, data, sdk).numpy()
        n = len(self.model["q"])
        if (
            self.synchronize
            and self.shift is None
            and t > 46
            and sdk.contacts[-1] & sdk.feet
            and not any(sdk.contacts[-4:-1])
        ):
            self.shift = int(np.clip(int(self.model["landing"]) + 1 - t, -4, 4))
        i = int(np.clip(t + (self.shift or 0), 0, n - 1))
        state = state_error(sdk.m, self.model["q"][i], self.model["v"][i], data.qpos, data.qvel)
        if t == 0:
            self.sent.extend([data.qpos[sdk.q[self.legs]].copy()] * self.lag)
        waiting = [
            past - (self.model["target"][j, self.legs] if j >= 0 else self.model["q"][0, sdk.q[self.legs]])
            for j, past in zip(range(i - self.lag, i), self.sent, strict=True)
        ]
        deviation = np.concatenate([state, *waiting])
        correction = -self.strength * (self.model["gains"][i] @ deviation)
        out = nominal.copy()
        out[self.legs] += correction.clip(-0.22, 0.22) / sdk.scale[self.legs]
        out = out.clip(-20, 20)
        self.sent.append((sdk.offset + sdk.scale * out)[self.legs])
        self.base.previous = out
        return torch.from_numpy(out)


def evaluate(task):
    delay, damping, seeds, strength, synchronize, model_dir = task
    model = None
    if strength:
        f = model_dir / f"feedback-{delay}-{damping}.npz"
        if read(f.with_suffix(".json"))["sha256"] != digest(f):
            raise ValueError("Changed local feedback model")
        with np.load(f, allow_pickle=False) as archive:
            model = dict(archive)
    rows = []
    for seed in seeds:
        actor = sim.command(delay)
        if model is not None:
            actor = StabilizedHop(actor, model, sim.legs, delay // 20, strength, synchronize)
        outcome = sim.run(delay, damping, seed, actor)
        rows.append(dict(seed=seed, delay_ms=delay, damping=damping, **outcome))
    return rows


BANDS = [(ms, gain) for ms in (0, 20, 40) for gain in ("sdk", "nominal")]


def study(a):
    global sim
    sim = HopSimulation(a.policy, a.model, a.sources)
    a.output.mkdir(parents=True, exist_ok=False)
    fit_seeds = list(range(902031, 902039))
    evaluation = {
        "validation_a": [496713, 496727, 496763, 496811],
        "validation_b": [603011, 603073, 603101, 603157],
    }
    options = [(0.0, False), (0.20, False), (0.45, False), (0.75, False), (0.45, True)]
    protocol = dict(
        policy=digest(a.policy),
        command=digest(a.model / "command.npz"),
        sources=digest(a.sources),
        simulator=digest(SDK / "assets/resource/pm01_edu.xml"),
        code=digest(Path(__file__)),
        training_search_starts=a.starts,
        training_start_base=942700,
        selection_seeds=fit_seeds,
        evaluation_seeds=evaluation,
        options=options,
        independent_test_used=False,
        criterion="Select feedback on training starts by strict completion, then survival. "
        "Retain the original per-band command if completions do not improve. "
        "Compare fixed selections on both validation groups and each delay.",
    )
    write(a.output / "protocol.json", protocol)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("fork")) as ex:
        list(ex.map(collect, [(ms, g, a.output, a.starts) for ms, g in BANDS]))
        list(ex.map(fit_band, [(ms, g, a.output) for ms, g in BANDS]))
        proposed = [
            (ms, g, fit_seeds, k, c, a.output)
            for ms, g in BANDS
            for k, c in options
            if k == 0 or (a.output / f"feedback-{ms}-{g}.json").exists()
        ]
        scores = {}
        for (ms, g, _, k, c, _), rows in zip(proposed, ex.map(evaluate, proposed), strict=True):
            scores.setdefault(f"{ms}-{g}", []).append(
                dict(
                    strength=k,
                    synchronize=c,
                    passed=sum(r["completed"] and r["success"] for r in rows),
                    survival_s=float(np.mean([r["survival_s"] for r in rows])),
                    cases=rows,
                )
            )
        write(a.output / "training-comparison.json", scores)
        selected = {}
        for key, rows in scores.items():
            best = max(rows, key=lambda r: (r["passed"], r["survival_s"]))
            if best["passed"] <= rows[0]["passed"]:
                best = rows[0]
            selected[key] = {k: best[k] for k in ("strength", "synchronize", "passed")}
        write(a.output / "selection.json", selected)
        baseline = [(ms, g, seeds, 0.0, False, a.output) for seeds in evaluation.values() for ms, g in BANDS]
        refs = list(ex.map(evaluate, baseline))
        checks = [
            (ms, g, seeds, opt["strength"], opt["synchronize"], a.output)
            for ms, g, seeds, _, _, _ in baseline
            for opt in [selected[f"{ms}-{g}"]]
        ]
        rerun = [i for i, task in enumerate(checks) if task[3]]
        candidates = refs.copy()
        for i, rows in zip(rerun, ex.map(evaluate, [checks[j] for j in rerun]), strict=True):
            candidates[i] = rows
        results = {}
        for j, name in enumerate(evaluation):
            results[name] = {}
            for label, run_rows in zip(("fixed", "feedback"), (refs, candidates), strict=True):
                rows = sum(run_rows[j * len(BANDS) : (j + 1) * len(BANDS)], [])
                results[name][label] = dict(cases=rows, passed=sum(r["completed"] and r["success"] for r in rows))
        write(a.output / "evaluation.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "model", "sources", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--starts", type=int, default=64, help="Maximum training starts to find each demonstration"
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.workers, args.starts) < 1:
        parser.error("Training starts and CPU workers must be positive")
    study(args)
