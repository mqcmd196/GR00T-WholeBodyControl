"""Locate the lowest collision point of each tracked torso, shoulder and hip in floor references."""

import argparse
from pathlib import Path

import joblib
import mujoco
import numpy as np

from pm01.multimotion_audit import MotionAudit
from pm01.paths import ASSETS, digest, read, write


BODIES = ("LINK_BASE", "LINK_TORSO_YAW", "LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R",
          "LINK_HIP_ROLL_L", "LINK_HIP_ROLL_R")


def lowest_local_point(audit, geom):
    m, d = audit.model, audit.data
    rotation = d.geom_xmat[geom].reshape(3, 3)
    down = -rotation[2]
    size = m.geom_size[geom]
    kind = m.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        point = np.sign(down) * size
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        point = down * size[0]
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        point = np.r_[down[:2] * size[0] / max(np.linalg.norm(down[:2]), 1e-12),
                      np.sign(down[2]) * size[1]]
    else:
        raise ValueError("Unsupported collision geometry on a tracked support body")
    world = d.geom_xpos[geom] + rotation @ point
    body = m.geom_bodyid[geom]
    return world[2], d.xmat[body].reshape(3, 3).T @ (world - d.xpos[body])


def prepare(panel, target, *, assets=ASSETS):
    motions = read(panel)["motions"]
    if not motions or len({m["key"] for m in motions}) != len(motions):
        raise ValueError("Expected distinct training motion keys")
    audit = MotionAudit(assets)
    model = audit.model
    body_ids = [model.body(body).id for body in BODIES]
    groups = [np.flatnonzero((model.geom_bodyid == b) & (model.geom_contype != 0)) for b in body_ids]
    if not all(len(ids) for ids in groups):
        raise ValueError("Missing collision geometry on a tracked support body")
    width = max(m["frames"][1] - m["frames"][0] for m in motions)
    points = np.zeros((len(motions), width, len(groups), 3), dtype=np.float32)
    active = np.zeros(points.shape[:-1], dtype=bool)
    for i, motion in enumerate(motions):
        if motion["split"] != "train" or digest(motion["path"]) != motion["sha256"]:
            raise ValueError(f"Invalid training reference {motion['key']}")
        data = joblib.load(motion["path"])
        poses = np.concatenate([data[k] for k in ("root_trans_offset", "root_rot", "dof")], axis=1)
        if data["fps"] != 50 or len(poses) != motion["frames"][1] - motion["frames"][0]:
            raise ValueError("Expected the original 50 Hz control frames")
        heights = audit.floor_heights(poses)
        for frame in np.flatnonzero(poses[:, 2] < .45):
            audit.data.qpos[:] = poses[frame]
            mujoco.mj_kinematics(model, audit.data)
            for j, ids in enumerate(groups):
                geom = ids[heights[frame, ids].argmin()]
                height, point = lowest_local_point(audit, geom)
                if abs(height - heights[frame, geom]) > 1e-6:
                    raise ValueError("Stored contact point disagrees with the collision surface")
                points[i, frame, j] = point
                active[i, frame, j] = abs(height) <= .015
    target.parent.mkdir(parents=True, exist_ok=True)
    keys = [r["key"] for r in motions]
    np.savez_compressed(target, points=points, active=active, keys=keys, bodies=BODIES)
    write(target.with_suffix(".json"), dict(panel=digest(panel), table=digest(target),
          active_by_body=dict(zip(BODIES, active.sum((0, 1)).tolist())),
          active_frames_by_clip=dict(zip(keys, active.any(2).sum(1).tolist()))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prepare(args.panel, args.output)
