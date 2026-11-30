"""Test a delay-compensated velocity teacher in the serial EngineAI simulator."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class GaitState:
    data: mujoco.MjData
    forecast: mujoco.MjData
    queue: deque
    history: list
    previous: np.ndarray
    filtered_speed: float = 0.0
    integral: float = 0.0
    bootstrap_cost: float | None = None

    def fork(self, model):
        data = mujoco.MjData(model)
        mujoco.mj_copyData(data, model, self.data)
        # Queue/history arrays are never mutated after insertion.
        return replace(
            self,
            data=data,
            forecast=mujoco.MjData(model),
            queue=self.queue.copy(),
            history=[h.copy() for h in self.history],
            previous=self.previous.copy(),
        )


class VelocityTeacher:
    def __init__(self, sdk, gait, residual):
        import MNN

        self.runtime = MNN
        source = gait / "assets/config/pm01_edu"
        self.config = cfg = yaml.safe_load((source / "rl_lab/default.yaml").read_text())
        policy = source / cfg["policy_file"]
        if sha(policy) != "a639e5215290a12e307e3425113a41900fe1e6e9cfec6a7cabf7124d9751b47a":
            raise ValueError("Unexpected EngineAI walking policy")
        self.net = MNN.Interpreter(str(policy))
        self.session = self.net.createSession({"backend": "CPU", "numThread": 1})
        self.input = self.net.getSessionInput(self.session, "obs")
        self.output = self.net.getSessionOutput(self.session, "actions")
        self.model = m = mujoco.MjModel.from_xml_path(
            str(sdk.resolve() / "assets/resource/pm01_edu.xml")
        )
        names = [
            j
            for limb in yaml.safe_load((source / "model/default.yaml").read_text())["limbs"]
            for j in limb["joints"]
        ]
        joints = [m.joint(name).id for name in names]
        self.q, self.dq = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.act = np.array([m.actuator("motor_" + name).id for name in names])
        if names[:23] != cfg["active_joint_names"] or not np.isclose(m.opt.timestep, 0.002):
            raise ValueError("Unexpected SDK joint order or timestep")
        self.neutral, self.kp, self.kd, self.scale = [
            np.concatenate(cfg[k])
            for k in ("default_joint_q", "joint_kp", "joint_kd", "action_scale")
        ]
        self.stand = np.concatenate(
            yaml.safe_load((source / "pd_stand/robot.yaml").read_text())["desired_joint_position"]
        )
        drive = sdk / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
        self.clamp = yaml.safe_load(drive.read_text())["joint_override_converter_param"][
            "damping_clamp"
        ]
        self.ranges = m.actuator_ctrlrange[self.act].T
        self.floor = m.geom("floor").id
        self.base = m.body("LINK_BASE").id
        self.foot_bodies = [m.body("LINK_FOOT_" + side).id for side in "LR"]
        self.feet = [
            i for i in range(m.ngeom) if m.geom_bodyid[i] in self.foot_bodies and m.geom_contype[i]
        ]
        self.residual = np.load(residual) if residual else np.zeros((12, 45))
        if self.residual.shape != (12, 45) or not np.isfinite(self.residual).all():
            raise ValueError("Expected 12 by 45 residual weights")

    def advance(self, state, position, damping):
        for _ in range(5):
            torque = self.kp * (position - state.qpos[self.q]) - damping * state.qvel[self.dq]
            state.ctrl[self.act] = torque.clip(*self.ranges)
            mujoco.mj_step(self.model, state)
        mujoco.mj_forward(self.model, state)

    def support(self, state):
        bodies = set()
        for contact in state.contact:
            if contact.dist <= 0 and self.floor in (contact.geom1, contact.geom2):
                other = contact.geom2 if self.floor == contact.geom1 else contact.geom1
                body = self.model.geom_bodyid[other]
                if body in self.foot_bodies:
                    bodies.add(body)
        return bodies

    def start(self, seed, delay):
        m = self.model
        state, forecast = mujoco.MjData(m), mujoco.MjData(m)
        rng = np.random.default_rng(seed)
        state.qpos[self.q] = self.stand
        state.qpos[self.q[:12]] += rng.uniform(-0.012, 0.012, 12)
        state.qpos[3:7] = Rotation.from_rotvec([*rng.uniform(-0.012, 0.012, 2), 0]).as_quat(
            scalar_first=True
        )
        mujoco.mj_forward(m, state)
        state.qpos[2] -= min(
            mujoco.mj_geomDistance(m, state, self.floor, g, 2.0, None) for g in self.feet
        )
        mujoco.mj_forward(m, state)
        queue = deque([state.qpos[self.q].copy() for _ in range(delay // 10)])
        hist = [deque(maxlen=15) for _ in range(5)]
        prev = np.zeros(23)
        return GaitState(state, forecast, queue, hist, prev)

    def step(
        self,
        gait,
        tick,
        damping,
        predict,
        cap,
        push,
        compensate,
        steer=False,
        stride=None,
        feedback=None,
        *,
        target_speed=None,
        lateral_speed=None,
        residual_scale=1.0,
    ):
        m = self.model
        state, forecast = gait.data, gait.forecast
        hist, prev, queue = gait.history, gait.previous, gait.queue
        observed = state
        if predict and queue:
            mujoco.mj_copyData(forecast, m, state)
            for queued in queue:
                self.advance(forecast, queued, damping)
            observed = forecast
        imu = Rotation.from_quat(observed.sensor("imu_quaternion").data, scalar_first=True)
        gravity = imu.inv().apply([0, 0, -1])
        omega = observed.sensor("imu_angular_velocity").data
        pos = (observed.qpos[self.q] - self.neutral)[:23]
        vel = observed.qvel[self.dq][:23]
        for buf, value in zip(hist, (pos, vel, prev, omega, gravity), strict=True):
            if not buf:
                buf.extend([value.copy()] * 14)
            buf.append(value.copy())
        goal = (
            min((tick + (len(queue) if predict else 0)) / 200, 1.0) * 2.2
            if target_speed is None
            else target_speed
        )
        # The official walking policy takes yaw rate and lateral speed commands.
        # Correct heading and lateral drift in the original world-forward task.
        yaw = np.arctan2(observed.xmat[self.base, 3], observed.xmat[self.base, 0])
        turn = np.clip(-1.4 * yaw, -0.55, 0.55) if steer else 0.0
        lateral = np.clip(-0.45 * observed.qpos[1], -0.18, 0.18) if steer else 0.0
        if lateral_speed is not None:
            lateral = lateral_speed
        obs = (
            np.concatenate(
                [np.asarray(h).ravel() for h in hist] + [[min(goal, cap), lateral, turn]]
            )
            .astype("f")
            .reshape(1, -1)
        )
        M = self.runtime
        self.input.copyFrom(
            M.Tensor((1, 1128), M.Halide_Type_Float, obs, M.Tensor_DimensionType_Caffe)
        )
        if self.net.runSession(self.session) != 0:
            raise RuntimeError("EngineAI policy failed")
        prev = np.asarray(self.output.getData()).clip(
            -self.config["action_clip"], self.config["action_clip"]
        )
        local = imu.inv().apply(observed.qvel[:3])
        features = np.r_[
            1.0,
            (goal - local[0]) / 2,
            local[1],
            gravity[:2],
            omega * 0.25,
            pos[:12] * 2,
            vel[:12] * 0.15,
            prev[:12] * 0.4,
            goal * 0.5,
        ]
        target = self.neutral.copy()
        target[:23] += prev * self.scale
        adjustment = residual_scale * (0.35 * np.tanh(self.residual @ features.clip(-2, 2)))
        target[:12] += adjustment
        if gait.bootstrap_cost is not None:
            gait.bootstrap_cost += float(np.mean(adjustment**2))
        if feedback is not None:
            gait.filtered_speed += 0.05 * (observed.qvel[0] - gait.filtered_speed)
            gait.integral = np.clip(
                0.99 * gait.integral + 0.01 * (2.3 - gait.filtered_speed), -1, 1
            )
        if push or stride is not None or feedback is not None:
            contacts = self.support(observed)
            error = np.clip(goal - local[0], 0, 1)
            for side, body in enumerate(self.foot_bodies):
                leg = side * 6
                if body in contacts:
                    target[leg + 4] += push * error
                if feedback is not None and tick >= 170:
                    # One mirrored controller acts on each leg in its local phase.
                    phase = 1.0 if body in contacts else -1.0
                    err = np.clip(2.3 - gait.filtered_speed, -1, 1)
                    features = np.array(
                        [
                            1.0,
                            phase,
                            err,
                            phase * err,
                            gait.integral,
                            gravity[0],
                            np.clip(vel[leg] * 0.15, -1, 1),
                            np.clip(vel[leg + 3] * 0.15, -1, 1),
                        ]
                    )
                    correction = 0.18 * np.tanh(feedback @ features)
                    strength = min(1.0, (tick - 170) / 60)
                    target[[leg, leg + 3, leg + 4]] += strength * correction
                if stride is not None:
                    # At full command, independently adjust the sagittal hip excursion
                    # and knee target of the supporting and advancing leg.
                    stance = body in contacts
                    ramp = goal / 2.2
                    hip, knee = stride[:2] if stance else stride[2:]
                    target[leg] += ramp * hip * (target[leg] - self.neutral[leg])
                    target[leg + 3] += ramp * knee
        if compensate:
            # Match the nominal drive torque at the predicted joint velocity via a
            # position command. Keep the SDK damping and actuator saturation active.
            target += ((damping - self.kd) * observed.qvel[self.dq] / self.kp).clip(-0.25, 0.25)
        queue.append(target)
        start = state.qpos[0]
        self.advance(state, queue.popleft(), damping)
        gait.previous = prev
        return float(state.qpos[0] - start) * 100

    def measure(
        self,
        condition,
        *,
        stride=None,
        feedback=None,
        trajectory=None,
        planner=None,
        compensate=False,
        steer=False,
        ticks=1000,
        speed_window=(300, 900),
    ):
        seed, delay, profile, predict, cap, push = condition
        gait = self.start(seed, delay)
        m, state = self.model, gait.data
        damping = self.kd if profile == "nominal" else self.kd.clip(*self.clamp)
        forward = []
        flight = []
        poses = [state.qpos.copy()] if trajectory is not None else None
        start_tick, stop_tick = speed_window
        if not (0 <= start_tick < stop_tick <= ticks and (stop_tick - start_tick) % 2 == 0):
            raise ValueError("Invalid 50 Hz scoring window")
        for tick in range(ticks):
            if planner:
                cap, push = planner.command(self, gait, tick, damping, cap, push)
            forward.append(
                self.step(
                    gait, tick, damping, predict, cap, push, compensate, steer, stride, feedback
                )
            )
            if start_tick <= tick < stop_tick:
                flight.append(not self.support(state))
            if poses is not None and tick % 2 == 1:
                poses.append(state.qpos.copy())
            if not np.isfinite(state.qpos).all():
                raise FloatingPointError("Nonfinite simulation")
            if state.qpos[2] < 0.48 or state.xmat[m.body("LINK_BASE").id, 8] < 0.7:
                break
        # Pair samples before scoring, matching the 50 Hz reference format.
        speeds = np.asarray(forward[start_tick:stop_tick])
        valid = len(speeds) == stop_tick - start_tick
        if valid:
            speeds = speeds.reshape(-1, 2).mean(axis=1)
        median, decile = (
            (float(np.median(speeds)), float(np.quantile(speeds, 0.1))) if valid else (None, None)
        )
        alive = (
            len(forward) == ticks
            and state.qpos[2] >= 0.48
            and state.xmat[m.body("LINK_BASE").id, 8] >= 0.7
        )
        if trajectory is not None:
            np.save(trajectory, np.array(poses))
        return dict(
            no_foot_contact_fraction=float(np.mean(flight)) if flight else None,
            compensate=compensate,
            steer=steer,
            seed=seed,
            delay_ms=delay,
            profile=profile,
            predict=predict,
            command_cap=cap,
            stance_ankle_gain=push,
            seconds=len(forward) * 0.01,
            completed=bool(alive),
            mean_mps=float(np.mean(speeds)) if valid else None,
            median_mps=median,
            p10_mps=decile,
            fast=bool(alive and median >= 2 and decile >= 1.7),
        )


def init_worker(sdk, gait, residual):
    global teacher
    teacher = VelocityTeacher(sdk, gait, residual)


def episode(condition):
    return teacher.measure(condition)


def main():
    import wandb

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "gait", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--residual", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    a = p.parse_args()
    if a.workers < 1:
        p.error("Positive worker count required")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(
            a.workers, initializer=init_worker, initargs=(a.sdk, a.gait, a.residual)
        ) as pool,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="native-speed-queue-prediction",
            dir=str(a.output.parent),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):

        def panel(params, seeds):
            return list(
                pool.map(
                    episode,
                    [
                        (s, d, k, *params)
                        for s in seeds
                        for d in (0, 20, 40)
                        for k in ("nominal", "sdk")
                    ],
                )
            )

        def rank(rows):
            return (
                sum(r["fast"] for r in rows),
                sum(r["completed"] for r in rows),
                float(
                    np.mean(
                        [
                            min(r["median_mps"] - 2, r["p10_mps"] - 1.7) if r["completed"] else -3
                            for r in rows
                        ]
                    )
                ),
            )

        candidates = [
            (True, cap, push) for cap in (1.0, 1.3, 1.6, 2.2) for push in (0.0, -0.12, 0.12)
        ]
        training = [panel(c, [80201]) for c in candidates]
        best = max(range(len(training)), key=lambda i: rank(training[i]))
        validation = panel(candidates[best], [81201, 81202])
        control = panel((False, 1.0, 0.0), [81201, 81202])
        confirmation = panel(candidates[best], [82201, 82202])
        approved = all(r["fast"] for r in validation + confirmation)
        report = dict(
            command_mps=2.2,
            train=training,
            selected=candidates[best],
            validation=validation,
            control=control,
            confirmation=confirmation,
            reference_eligible=approved,
            residual_sha256=sha(a.residual) if a.residual else None,
            wandb=run.url,
        )
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(a.output)
        for label, rows in [
            ("control", control),
            ("validation", validation),
            ("confirmation", confirmation),
        ]:
            run.summary.update(
                {
                    label + "/fast": rank(rows)[0],
                    label + "/completed": rank(rows)[1],
                    label + "/cases": len(rows),
                }
            )
        run.summary["reference_eligible"] = approved
        if not a.no_wandb:
            run.save(
                str(a.output.resolve()), base_path=str(a.output.parent.resolve()), policy="now"
            )


if __name__ == "__main__":
    main()
