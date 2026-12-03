"""Project captured PM01 training poses out of self-contact before SDK replay."""

import mujoco
import numpy as np


def project(item, audit, *, max_correction=0.15):
    model = audit.model
    data = audit.data
    q = np.asarray(item["dof"], dtype=float)
    if item["fps"] != 50:
        raise ValueError("Contact projection expects 50 Hz training poses")
    bounds = model.jnt_range[1:]
    center = bounds.mean(1, keepdims=True)
    lo, hi = (center + 0.9 * (bounds - center)).T
    poses = np.c_[item["root_trans_offset"], item["root_rot"], q]
    change = np.zeros_like(q)
    jac = [np.empty((3, model.nv)) for _ in range(2)]
    for _ in range(5):
        needed = np.zeros_like(q)
        for i, pose in enumerate(poses):
            data.qpos[:] = pose
            for _ in range(20):
                mujoco.mj_fwdPosition(model, data)
                pairs = {}
                for ct in data.contact:
                    bodies = tuple(int(model.geom_bodyid[g]) for g in ct.geom)
                    if 0 in bodies or ct.dist >= -0.0003:
                        continue
                    if bodies not in pairs or pairs[bodies][0] > ct.dist:
                        pairs[bodies] = (float(ct.dist), ct.pos.copy(), ct.frame[:3].copy())
                if not pairs:
                    break
                rows, gaps = [], []
                for bodies, (depth, pos, normal) in pairs.items():
                    for matrix, body in zip(jac, bodies, strict=True):
                        mujoco.mj_jac(model, data, matrix, None, pos, body)
                    rows.append(normal @ (jac[1][:, 6:] - jac[0][:, 6:]))
                    gaps.append(0.0007 - depth)
                J = np.stack(rows)
                step = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(len(J)), gaps)
                data.qpos[7:] = np.clip(data.qpos[7:] + step.clip(-0.035, 0.035), lo, hi)
            needed[i] = data.qpos[7:] - pose[7:]
        if np.max(abs(needed)) < 1e-7:
            break
        # Spread a localized correction into adjacent frames to preserve the approach velocity.
        kernel = np.array([0.1, 0.25, 0.5, 0.8, 1, 0.8, 0.5, 0.25, 0.1])
        smooth = np.zeros_like(q)
        for i in np.flatnonzero(np.max(abs(needed), axis=1) > 1e-7):
            lo_i, hi_i = max(0, i - 4), min(len(q), i + 5)
            part = kernel[lo_i - i + 4 : hi_i - i + 4, None] * needed[i]
            old = smooth[lo_i:hi_i]
            smooth[lo_i:hi_i] = np.where(abs(part) > abs(old), part, old)
        change = np.clip(change + smooth, -max_correction, max_correction)
        poses[:, 7:] = np.clip(q + change, lo, hi)
    low = audit.floor_heights(poses).min(axis=1)
    lift = np.maximum(0.0, 0.0001 - low)
    for i in range(1, len(lift)):
        lift[i] = max(lift[i], lift[i - 1] - 0.003)
    for i in range(len(lift) - 2, -1, -1):
        lift[i] = max(lift[i], lift[i + 1] - 0.003)
    poses[:, 2] += lift
    fixed = dict(item)
    fixed["dof"] = poses[:, 7:].astype("f")
    fixed["root_trans_offset"] = poses[:, :3].astype("f")
    fixed["pose_aa"] = item["pose_aa"].copy()
    fixed["pose_aa"][:, 1:] = fixed["dof"][:, :, None] * model.jnt_axis[1:]
    quality = audit.check(fixed)
    return fixed, dict(
        geometry=quality,
        max_joint_change_rad=float(np.abs(fixed["dof"] - q).max()),
        max_extra_lift_m=float(lift.max()),
    )
