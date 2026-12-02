"""Extend a straight PM01 running command using a continuous stride from its reference."""

import numpy as np
from scipy.spatial.transform import Rotation


def extend(item, seconds):
    from pm01.multimotion_audit import MotionAudit

    if (
        not np.isfinite(seconds)
        or not 9 <= seconds <= 60
        or not np.isclose(round(seconds * 50) / 50, seconds)
    ):
        raise ValueError("Expected a 50 Hz running duration between 9 and 60 seconds")
    n = int(round(seconds * 50)) + 46
    q = item["dof"]
    if len(q) >= n:
        return item, None
    root = item["root_trans_offset"]
    quat = item["root_rot"]
    d = np.gradient(q, 0.02, axis=0)
    v = np.gradient(root, 0.02, axis=0)
    axes = Rotation.from_quat(quat, scalar_first=True).as_matrix()[:, :, :2].reshape(-1, 6)
    # Match positions AND velocities across six successive samples. Both sides are
    # taken from steady forward running, after acceleration and before the lookahead tail.
    state = np.column_stack((q, 0.08 * d, 5 * root[:, 2], 0.5 * v, axes))
    overlap = 6
    candidates = []
    for a in range(175, len(q) - 150):
        starts = np.arange(a + 100, min(a + 200, len(q) - 50))
        if not len(starts):
            continue
        speed = (root[starts, 0] - root[a, 0]) * 50 / (starts - a)
        stops = starts[(speed >= 2.0) & (speed <= 2.4)]
        if len(stops):
            indices = stops[:, None] + np.arange(overlap)
            error = np.square(state[indices] - state[a : a + overlap]).mean(axis=(1, 2))
            j = int(np.argmin(error))
            candidates.append((float(error[j]), a, int(stops[j])))
    if not candidates:
        raise ValueError("No steady forward stride of at least two seconds")
    cost, a, b = min(candidates)
    indices = a + (np.arange(n - b) % (b - a))
    cycle = 1 + np.arange(n - b) // (b - a)
    delta = root[b, :2] - root[a, :2]
    phase = indices - a
    blend_rows = np.flatnonzero(phase < overlap)
    phase0 = phase[blend_rows]
    alpha = (1 - np.cos(np.pi * phase0 / (overlap - 1))) / 2
    repeated = {}
    for name in ("root_trans_offset", "root_rot", "dof", "pose_aa"):
        data = item[name]
        segment = data[indices].copy()
        old = data[b + phase0].copy()
        new = segment[blend_rows].copy()
        if name == "root_trans_offset":
            old[:, :2] -= delta
        if name == "root_rot":
            old *= np.where((old * new).sum(axis=1, keepdims=True) < 0, -1, 1)
        weight = alpha.reshape((-1,) + (1,) * (old.ndim - 1))
        segment[blend_rows] = (1 - weight) * old + weight * new
        if name == "root_rot":
            segment /= np.linalg.norm(segment, axis=1, keepdims=True)
        if name == "root_trans_offset":
            segment[:, :2] += cycle[:, None] * delta
        repeated[name] = np.concatenate((data[:b], segment))
    repeated["fps"] = 50
    repeated["pose_aa"][:, 0] = Rotation.from_quat(
        repeated["root_rot"], scalar_first=True
    ).as_rotvec()
    quality = MotionAudit().check(repeated)
    if not quality["accepted"]:
        raise ValueError(f"Repeated stride failed geometry checks: {quality}")
    return repeated, dict(
        start_frame=a, end_frame=b, blend_frames=overlap, match_cost=cost, geometry=quality
    )
