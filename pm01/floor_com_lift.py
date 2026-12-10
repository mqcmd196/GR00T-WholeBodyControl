"""Reward a rising reference's upward whole-body motion on the PM01 floor-training subset."""

import numpy as np
import torch

from pm01.paths import WORK, read


def reference_com_height(model, qpos):
    import mujoco

    if model.nq != qpos.shape[1] or not np.isfinite(qpos).all():
        raise ValueError("Invalid free-base configuration sequence")
    data = mujoco.MjData(model)
    height = np.empty(len(qpos))
    for i, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        height[i] = data.subtree_com[0, 2]
    return height


def lift_credit(actual_vz, target_vz):
    # Zero at rest or on descent, maximum at requested speed, decreasing for overshoot.
    target = target_vz.clamp_min(.1)
    ratio = actual_vz / target
    return ratio.clamp(0, 1) * torch.exp(-(ratio - 1).clamp_min(0).square())


class FloorLift:
    def __init__(self, cmd):
        device = cmd.motion_ids.device
        with np.load(WORK / "floor-com.npz", allow_pickle=False) as data:
            keys = data["keys"].tolist()
            self.speed = torch.as_tensor(data["com_vz"], device=device)
            self.length = torch.as_tensor(data["lengths"], device=device)
            self.low = torch.as_tensor(data["low"], device=device)
        library = list(cmd.motion_lib.curr_motion_keys)
        if not set(keys) <= set(library) or len(set(keys)) != len(keys):
            raise ValueError("Missing or repeated floor-training reference")
        index = {key: i for i, key in enumerate(keys)}
        self.lookup = cmd.motion_ids.new_tensor([index.get(k, -1) for k in library])
        extra = {r["key"] for r in read(WORK / "exercise-panel.json")["motions"]}
        if not extra <= set(keys):
            raise ValueError("Exercise references are missing from the floor table")
        self.exercise = torch.tensor([k in extra for k in keys], device=device)
        robot = cmd.robot
        mass = robot.root_physx_view.get_masses().to(device)
        if mass.shape != robot.data.body_com_lin_vel_w.shape[:2] or not torch.isfinite(mass).all() or (mass <= 0).any():
            raise ValueError("Per-environment link masses disagree with physical velocity data")
        self.weights = mass / mass.sum(1, keepdim=True)
        self.counts = torch.zeros(4, dtype=torch.long, device=device)
        self.exercise_counts = torch.zeros(2, dtype=torch.long, device=device)
        self.sums = torch.zeros(3, dtype=torch.float64, device=device)
        self.readback = None

    def measure(self, cmd, placement=None):
        row = self.lookup[cmd.motion_ids.long()]
        phase = (cmd.motion_start_time_steps + cmd.time_steps).long()
        key = row.clamp_min(0)
        frame = phase.clamp(0, self.speed.shape[1] - 1)
        desired = self.speed[key, frame]
        enabled = (row >= 0) & (phase >= 0) & (phase < self.length[key]) & self.low[key, frame] & (desired > .1)
        actual = (cmd.robot.data.body_com_lin_vel_w[..., 2] * self.weights).sum(1)
        reward = torch.where(enabled, lift_credit(actual, desired), 0.)
        if placement is not None:
            reward = placement.apply(cmd, key, frame, enabled, reward)
        self.counts += torch.stack((enabled.sum(), (enabled & (actual <= 0)).sum(),
                                    (reward > 0).sum(), (enabled & (actual >= desired)).sum()))
        exercise = self.exercise[key] & enabled
        self.exercise_counts += torch.stack((exercise.sum(), (exercise & (reward > 0)).sum()))
        self.sums += torch.stack(((actual * enabled).sum(), (desired * enabled).sum(), reward.sum())).to(torch.float64)
        if self.readback is None:
            raw = cmd.robot.root_physx_view.get_link_velocities()[..., 2]
            physical = (raw * self.weights).sum(1)
            torch.testing.assert_close(actual, physical, atol=1e-5, rtol=1e-5)
            self.readback = float((physical - actual).abs().max())
        return reward


def upward_com_tracking(env, command_name):
    cmd = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "pm01_floor_lift"):
        cmd.pm01_floor_lift = FloorLift(cmd)
    return cmd.pm01_floor_lift.measure(cmd)
