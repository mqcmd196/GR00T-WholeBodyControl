"""Collect and verify physically simulated PM01 jumping demonstrations with a fixed SONIC balance controller."""

import argparse
from collections import deque
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import OfficialStand, SDKWalk, settings, stand_pose
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance, standing_reference

# Depth, hip/knee and ankle/knee ratios, hip/ankle extension, three durations, landing flexion, action gain.
BOUNDS = np.array(
    [
        [0.45, 1.6],
        [0.24, 0.75],
        [0.20, 0.70],
        [-0.35, 0.15],
        [-0.48, 0.06],
        [0.06, 0.23],
        [0.05, 0.40],
        [0.14, 0.36],
        [0.20, 0.78],
        [0.5, 1.7],
    ]
)
DEFAULT = np.array([0.9, 0.5, 0.45, -0.18, -0.24, 0.12, 0.10, 0.20, 0.42, 1.0])
EPISODE_FRAMES = 165
TRAIN_STARTS = {
    False: [(20, "sdk", 393), (40, "nominal", 422)],
    True: [(0, "sdk", 6781), (20, "sdk", 6782), (40, "nominal", 6783), (0, "nominal", 6784)],
}


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def leg_offsets(frame, parameters, touchdown=None):
    depth, hip, ankle, extend, plantar, push, extra, air, flex, _ = parameters
    crouch = np.array([-hip * depth, depth, -ankle * depth])
    thrust = np.array([extend, 0.015, plantar])
    landing = np.array([-0.35 * flex, flex, -0.40 * flex])
    if touchdown is not None:
        return landing * (1 - smooth((frame - touchdown) / 30))
    t = frame * 0.02
    if t < 0.24:
        return np.zeros(3)
    if t < 0.88:
        return crouch * smooth((t - 0.24) / 0.64)
    t -= 0.88
    if t < push:
        return crouch + (thrust - crouch) * smooth(t / push)
    t -= push
    if t < extra:
        return thrust
    t -= extra
    if t < air:
        return thrust + (landing - thrust) * smooth(t / air)
    return landing * (1 - smooth((t - air) / 0.60))


def evaluate_jump(heights, contacts, posture, feet, *, first_takeoff=0, expected_frames=EPISODE_FRAMES):
    """Both soles must clear the floor before a feet-only landing and one second of stable standing."""
    posture = np.asarray(posture)
    stable = (
        len(posture) == expected_frames and (posture[-50:, 0] > 0.63).all() and (posture[-50:, 1] > 0.88).all()
    )
    clean = all(g.issubset(feet) for g in contacts)
    start = None
    peak = 0.0
    flight = 0
    feet_landed = False
    held = False
    for i, ground in enumerate(contacts):
        if not ground and i >= first_takeoff:
            if start is None and i > 0 and bool(contacts[i - 1] & feet):
                start = i
        elif start is not None:
            ticks = i - start
            apex = max(heights[start:i])
            if ticks >= 2 and apex > peak and ground:
                peak = apex
                flight = ticks
                feet_landed = bool(ground & feet)
                held = (
                    feet_landed
                    and len(posture) - i >= 50
                    and all(g.issubset(feet) for g in contacts[i:])
                    and (posture[i + 15 :, 0] > 0.57).all()
                    and (posture[i + 15 :, 1] > 0.80).all()
                )
            start = None
    return dict(
        clearance_m=float(peak),
        consecutive_flight_ticks=flight,
        landed=feet_landed,
        feet_only_landing_and_hold=bool(held),
        stable_end=bool(stable),
        body_contact=not clean,
        frames=len(posture),
        success=bool(peak >= 0.035 and flight >= 3 and held and stable and clean),
    )


class JumpTeacher:
    def __init__(self, policy):
        torch.set_num_threads(1)
        cfg = settings()
        self.sdk = OfficialStand(cfg, stand_pose(SDKWalk(cfg).names))
        self.actor = load_actor(policy)
        self.reference = standing_reference(self.sdk)
        self.nominal = self.sdk.kd.copy()
        self.clamp = OmegaConf.load(
            SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
        ).joint_override_converter_param.damping_clamp
        m = self.sdk.m
        self.floor = m.geom("floor").id
        self.feet = {m.body("LINK_FOOT_" + side).id for side in "LR"}
        self.soles = np.flatnonzero(np.isin(m.geom_bodyid, list(self.feet)) & (m.geom_group == 3))
        if len(self.soles) != 4 or not np.all(m.geom_type[self.soles] == mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError("Expected the four SDK foot collision boxes")
        self.joints = [
            [i for i, n in enumerate(self.sdk.names) if k + "_" in n]
            for k in ("HIP_PITCH", "KNEE_PITCH", "ANKLE_PITCH")
        ]
        if any(len(pair) != 2 for pair in self.joints):
            raise ValueError("Unexpected EDU joint names")

    @torch.inference_mode()
    def rollout(self, parameters, condition, feedback, output=None, *, collect_action=None, observe_action=None):
        delay, damping, seed = condition
        sim = self.sdk
        sim.kd = self.nominal if damping == "nominal" else self.nominal.clip(*self.clamp)
        data = sim.init(self.reference)
        rng = np.random.default_rng(seed)
        data.qpos[sim.q] += rng.uniform(-0.008, 0.008, 24)
        data.qvel[sim.dq] += rng.uniform(-0.008, 0.008, 24)
        mujoco.mj_forward(sim.m, data)
        fifo = deque([data.qpos[sim.q].copy() for _ in range(delay // 20)])
        hist = [deque(maxlen=10) for _ in range(5)]
        previous = np.zeros(24)
        heights = []
        contacts = []
        posture = []
        poses = []
        peak_speed = 0.0
        touchdown = None
        for i in range(EPISODE_FRAMES):
            obs = sim.observations(data, self.reference, 0, previous, hist)
            previous = self.actor(obs).reshape(-1).numpy().clip(-20, 20)
            if observe_action is not None:
                base = previous.copy()
            offsets = leg_offsets(i, parameters, touchdown)
            for ids, value in zip(self.joints, offsets, strict=True):
                previous[ids] += parameters[-1] * value / sim.scale[ids]
            if observe_action is not None:
                observe_action(i, touchdown, base, previous)
            if collect_action is not None:
                previous = collect_action(sim, data, i, previous)
            advance(sim, data, previous, fifo)
            g = self.soles
            heights.append(
                float((data.geom_xpos[g, 2] - (abs(data.geom_xmat[g, 6:9]) * sim.m.geom_size[g]).sum(1)).min())
            )
            ground = {
                int(sim.m.geom_bodyid[c.geom2 if c.geom1 == self.floor else c.geom1])
                for c in data.contact
                if c.dist <= 0 and self.floor in c.geom
            }
            if (
                feedback
                and i > 45
                and touchdown is None
                and ground
                and len(contacts) >= 3
                and not any(contacts[-3:])
            ):
                touchdown = i
            contacts.append(ground)
            posture.append((data.qpos[2], data.xmat[sim.base, 8]))
            peak_speed = max(peak_speed, float(data.qvel[2]))
            if output is not None:
                poses.append(data.qpos.copy())
            if data.qpos[2] < 0.4 or data.xmat[sim.base, 8] < 0.52:
                break
        if output is not None:
            np.save(output, np.array(poses))
        result = evaluate_jump(heights, contacts, posture, self.feet, first_takeoff=40)
        distance = result["clearance_m"]
        stable = result["stable_end"]
        clean = result["feet_only_landing_and_hold"]
        fraction = len(posture) / EPISODE_FRAMES
        if feedback:
            score = (
                0.07 * min(0.06, distance) / 0.06
                + 0.10 * fraction
                + 0.12 * stable
                + 0.10 * clean
                + 0.04 * (not result["body_contact"])
                + 0.03 * posture[-1][1]
                + 0.025 * min(1.2, peak_speed)
            )
        else:
            score = (
                1.1 * min(0.11, distance)
                + 0.026 * min(2.2, peak_speed)
                + 0.06 * fraction
                + 0.045 * stable
                + 0.04 * clean
                + 0.025 * (not result["body_contact"])
                + 0.03 * posture[-1][1]
                - 0.035 * abs(posture[-1][0] - 0.76)
            )
        return dict(
            **result, score=float(score), peak_vertical_mps=peak_speed, delay_ms=delay, damping=damping, seed=seed
        )


def worker_init(policy):
    global simulator
    simulator = JumpTeacher(policy)


def simulate_task(task):
    return simulator.rollout(*task)


def search(args):
    feedback = args.prior is not None
    rng = np.random.default_rng(81759 if feedback else 32571)
    mean = np.array(read(args.prior)["parameters"]) if feedback else DEFAULT.copy()
    if (
        mean.shape != (10,)
        or not np.isfinite(mean).all()
        or (mean < BOUNDS[:, 0]).any()
        or (mean > BOUNDS[:, 1]).any()
    ):
        raise ValueError("Invalid teacher parameters")
    std = (BOUNDS[:, 1] - BOUNDS[:, 0]) * (0.14 if feedback else 0.23)
    training = TRAIN_STARTS[feedback]
    seeds = (56381, 15203) if feedback else (5571, 8001)
    validation = [(ms, gain, seed) for ms in (0, 20, 40) for gain in ("nominal", "sdk") for seed in seeds]
    args.out.mkdir(exist_ok=False, parents=True)
    write(
        args.out / "plan.json",
        dict(
            train=training,
            validation=validation,
            controller=digest(args.policy),
            feedback=feedback,
            generations=args.generations,
            workers=args.workers,
        ),
    )
    rows = []
    best = -np.inf
    selected = None
    with multiprocessing.get_context("fork").Pool(
        args.workers, initializer=worker_init, initargs=(args.policy,)
    ) as pool:
        for gen in range(args.generations):
            population = np.clip(rng.normal(mean, std, size=(16, len(mean))), BOUNDS[:, 0], BOUNDS[:, 1])
            population[0] = mean
            outcomes = pool.map(simulate_task, [(p, k, feedback, None) for p in population for k in training])
            scores = np.array([r["score"] for r in outcomes]).reshape(len(population), len(training))
            ranks = (0.65 * scores.min(1) + 0.35 * scores.mean(1)) if feedback else scores.min(1)
            win = int(np.argmax(ranks))
            if ranks[win] > best:
                best = ranks[win]
                selected = population[win].copy()
            elite = population[np.argsort(ranks)[-4:]]
            mean = 0.2 * mean + 0.8 * elite.mean(0)
            std = np.maximum((BOUNDS[:, 1] - BOUNDS[:, 0]) * 0.035, 0.35 * std + 0.65 * elite.std(0))
            rows.append(
                dict(
                    generation=gen,
                    training_score=float(ranks[win]),
                    parameters=population[win].tolist(),
                    training=outcomes[win * len(training) : (win + 1) * len(training)],
                )
            )
            write(args.out / "progress.json", dict(generations=rows, selected=selected.tolist()))
        write(args.out / "selection.json", dict(parameters=selected.tolist(), train_score=best))
        tasks = [(selected, k, feedback, args.out / f"train-{k[0]}-{k[1]}-{k[2]}.npy") for k in training]
        results = pool.map(simulate_task, tasks + [(selected, k, feedback, None) for k in validation])
    write(
        args.out / "audit.json",
        dict(
            generations=rows,
            train=results[: len(training)],
            validation=results[len(training) :],
            gpu_seconds=0,
            selected=selected.tolist(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("policy", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--prior", type=Path, help="Use the selected open-loop training parameters and add touchdown feedback"
    )
    p.add_argument("--generations", type=int, default=14)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if min(args.generations, args.workers) < 1:
        p.error("Positive worker and generation counts are required")
    search(args)
