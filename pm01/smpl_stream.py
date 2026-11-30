"""Generate the SONIC pose horizon from a causal 50 Hz SMPL-24 stream."""

import numpy as np
from scipy.spatial.transform import Rotation


def preview(poses, previous, method):
    """Return N x 10 x 72. The first predicted sample is the measured pose."""
    now = np.asarray(poses, dtype=np.float32).reshape(-1, 24, 3)
    if len(now) == 0 or not np.isfinite(now).all():
        raise ValueError("Expected finite SMPL poses")
    if method == "hold":
        return np.repeat(now.reshape(-1, 1, 72), 10, axis=1)
    if method != "predict":
        raise ValueError("Expected hold or predict")
    last = np.asarray(previous, dtype=np.float32).reshape(now.shape)
    r = Rotation.from_rotvec(now.reshape(-1, 3))
    before = Rotation.from_rotvec(last.reshape(-1, 3))
    delta = (before.inv() * r).as_rotvec().reshape(-1, 24, 3)
    norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    # Cap joint angular speed at 10 rad/s and decay it over four control ticks.
    delta *= np.minimum(1, 0.2 / np.maximum(norm, 1e-12))
    steps = 4 * (1 - np.exp(-np.arange(10) / 4))
    advance = (delta[:, None] * steps[None, :, None, None]).reshape(-1, 3)
    measured = np.broadcast_to(r.as_quat().reshape(-1, 1, 24, 4), (len(now), 10, 24, 4))
    pred = Rotation.from_quat(measured.reshape(-1, 4)) * Rotation.from_rotvec(advance)
    return pred.as_rotvec().reshape(-1, 10, 72).astype("f")


def recording(poses, method):
    from pm01.modalities import smpl_axis_angle

    poses = np.asarray(poses).reshape(-1, 72)
    prev = np.concatenate([poses[:1], poses[:-1]])
    xyz, quat = [], []
    for start in range(0, len(poses), 32):
        f = preview(poses[start : start + 32], prev[start : start + 32], method)
        j, r = smpl_axis_angle(f.reshape(-1, 72))
        xyz.append(j.reshape(-1, 10, 24, 3))
        quat.append(r.reshape(-1, 10, 4))
    return dict(local_joints=np.concatenate(xyz), root_wxyz=np.concatenate(quat))
