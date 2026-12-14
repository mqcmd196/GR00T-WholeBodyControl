"""Project a recorded arm trajectory out of self-collision while preserving the base and legs."""

import mujoco
import numpy as np
import osqp
from scipy import sparse


def contact_rows(audit, item, arm_joints):
    m, data = audit.model, audit.data
    columns = m.jnt_dofadr[arm_joints]
    coefficients, indices, frames, distances = [], [], [], []
    jac1, jac2 = np.empty((3, m.nv)), np.empty((3, m.nv))
    worst = 0.0
    for tick, q in enumerate(item["dof"]):
        data.qpos[:] = np.r_[item["root_trans_offset"][tick], item["root_rot"][tick], q]
        mujoco.mj_forward(m, data)
        for c in data.contact:
            if c.dist >= 0:
                continue
            worst = max(worst, -float(c.dist))
            a, b = m.geom_bodyid[c.geom]
            mujoco.mj_jac(m, data, jac1, None, c.pos, a)
            mujoco.mj_jac(m, data, jac2, None, c.pos, b)
            normal = c.frame[:3] @ (jac2[:, columns] - jac1[:, columns])
            if np.linalg.norm(normal) <= 1e-7:
                continue
            frames.extend([len(distances)] * len(columns))
            indices.extend(tick * len(columns) + np.arange(len(columns)))
            coefficients.extend(normal)
            distances.append(float(c.dist))
    shape = (len(distances), len(item["dof"]) * len(columns))
    return sparse.coo_matrix((coefficients, (frames, indices)), shape=shape).tocsc(), np.array(distances), worst


def project(audit, motion):
    m = audit.model
    arms = np.array([j for j in range(1, m.njnt) if any(k in m.joint(j).name for k in ("SHOULDER", "ELBOW"))])
    if len(arms) != 10 or motion["fps"] != 50:
        raise ValueError("Expected ten named PM01 EDU arm joints and a 50 Hz recording")
    order = m.jnt_qposadr[arms] - 7
    original = motion["dof"][:, order].astype(float)
    n, width = original.shape
    step = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    diff = sparse.kron(step, sparse.eye(width), format="csc")
    eye = sparse.eye(n * width, format="csc")
    cost = sparse.triu(eye + 12 * (diff.T @ diff), format="csc")
    limit = m.jnt_range[arms]
    soft = limit.mean(axis=1)[:, None] + 0.9 * (limit - limit.mean(axis=1)[:, None])
    cap = np.full_like(original, 0.25)
    cap[0] = 0.05
    lo, hi = np.maximum(soft[:, 0] - original, -cap), np.minimum(soft[:, 1] - original, cap)
    speed = audit.velocity_limits[order] * 0.02
    vel = np.diff(original, axis=0)
    result = dict(motion, dof=motion["dof"].copy(), pose_aa=motion["pose_aa"].copy())
    history = []
    offset = np.zeros(original.size)
    for _ in range(10):
        contacts, distance, worst = contact_rows(audit, result, arms)
        history.append(dict(penetration_m=worst, linearized_contacts=int(len(distance))))
        if worst <= 0.00095 or not len(distance):
            break
        # Linearize around the current path, and solve for the total displacement from the recording.
        lower = np.r_[lo.ravel(), (-speed - vel).ravel(), contacts @ offset - distance + 0.0002]
        upper = np.r_[hi.ravel(), (speed - vel).ravel(), np.full(len(distance), np.inf)]
        constraints = sparse.vstack((eye, diff, contacts), format="csc")
        qp = osqp.OSQP()
        qp.setup(
            P=cost,
            q=np.zeros(original.size),
            A=constraints,
            l=lower,
            u=upper,
            max_iter=6000,
            eps_abs=0.00002,
            eps_rel=0.00002,
            verbose=False,
        )
        sol = qp.solve()
        history[-1]["solver"] = sol.info.status
        if sol.info.status_val not in (1, 2) or not np.isfinite(sol.x).all():
            break
        # Damp the update because mesh contacts and their normals can change between poses.
        offset += 0.8 * (sol.x - offset)
        result["dof"][:, order] = original + offset.reshape(n, width)
    result["pose_aa"][:, order + 1] = result["dof"][:, order, None] * m.jnt_axis[arms]
    return result, dict(history=history, max_arm_change_rad=float(np.abs(offset).max()))
