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


def advance(sdk, data, action, fifo, *, interpolate_from=None):
    if action.shape != (24,) or not np.isfinite(action).all():
        raise ValueError("Invalid PM01 action")
    fifo.append(sdk.offset + sdk.scale * action)
    target = fifo.popleft()
    lo, hi = sdk.m.actuator_ctrlrange[sdk.act].T
    for substep in range(1, 11):
        requested = target
        if interpolate_from is not None:
            requested = interpolate_from + (substep / 10) * (target - interpolate_from)
        torque = sdk.kp * (requested - data.qpos[sdk.q]) - sdk.kd * data.qvel[sdk.dq]
        data.ctrl[sdk.act] = torque.clip(lo, hi)
        mujoco.mj_step(sdk.m, data)
    mujoco.mj_forward(sdk.m, data)
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise FloatingPointError("Nonfinite simulator state")


def control_reference(motion, joint_indices):
    """Build just the control inputs of a 50 Hz retargeted plan, in Isaac action order."""
    import torch

    from pm01.direct_teacher_observations import root_trajectory_features

    if motion["fps"] != 50:
        raise ValueError("Live planner references must be sampled at 50 Hz")
    q = motion["dof"][:, joint_indices]
    if len(q) < 3:
        raise ValueError("A planning horizon needs at least three poses")
    dq = np.diff(q, axis=0) / 0.02
    # Match Humanoid_Batch.fk_batch's endpoint convention used during training.
    dq = np.concatenate([dq, dq[-2:-1]])
    root = motion["root_trans_offset"]
    quaternion = motion["root_rot"]
    future = np.minimum(np.arange(len(q))[:, None] + 5 * np.arange(10), len(q) - 1)
    features = root_trajectory_features(
        torch.from_numpy(root[future]), torch.from_numpy(quaternion[future])
    )
    return dict(
        dof_pos=q,
        dof_vel=dq,
        root_pos_w=root,
        root_quat_w=quaternion,
        future=future,
        root_features=features.flatten(1).numpy(),
    )
