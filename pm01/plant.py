"""Shared single-tick dynamics for the PM01 serial SDK."""

import mujoco
import numpy as np


def standing_reference(sdk):
    from pm01.evaluate import stand_pose

    pose = stand_pose(sdk.names)
    return dict(
        root_pos_w=np.array([[0.0, 0.0, 0.8]]),
        root_quat_w=np.array([[1.0, 0.0, 0.0, 0.0]]),
        dof_pos=pose[None],
        dof_vel=np.zeros((1, 24)),
        body_lin_vel_w=np.zeros((1, 1, 3)),
        body_ang_vel_w=np.zeros((1, 1, 3)),
        root_features=np.tile([0.0, 0.0, 0.8, 1, 0, 0, 1, 0, 0], (1, 10)),
        future=np.zeros((1, 10), dtype=int),
    )


def advance(sdk, data, action, fifo):
    if action.shape != (24,) or not np.isfinite(action).all():
        raise ValueError("Invalid PM01 action")
    fifo.append(sdk.offset + sdk.scale * action)
    target = fifo.popleft()
    lo, hi = sdk.m.actuator_ctrlrange[sdk.act].T
    for _ in range(10):
        torque = sdk.kp * (target - data.qpos[sdk.q]) - sdk.kd * data.qvel[sdk.dq]
        data.ctrl[sdk.act] = torque.clip(lo, hi)
        mujoco.mj_step(sdk.m, data)
    mujoco.mj_forward(sdk.m, data)
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise FloatingPointError("Nonfinite simulator state")
