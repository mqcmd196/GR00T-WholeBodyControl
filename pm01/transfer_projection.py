"""Explicit local kinematic projection, not a full nonlinear retargeter."""

import re
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from pm01.paths import REPO, ASSETS


def urdf_axes(path, angles):
    joints = ET.parse(path).getroot().findall("joint")
    by_child = {j.find("child").get("link"): j for j in joints}
    cache = {}
    axes = {}

    def orientation(link):
        if link in cache:
            return cache[link]
        if link not in by_child:
            return np.eye(3)
        j = by_child[link]
        origin = j.find("origin")
        rpy = (
            np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            if origin is not None
            else np.zeros(3)
        )
        rot = (
            orientation(j.find("parent").get("link")) @ Rotation.from_euler("xyz", rpy).as_matrix()
        )
        if j.get("type") != "fixed":
            axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
            axes[j.get("name")] = rot @ axis
            rot = rot @ Rotation.from_rotvec(axis * angles.get(j.get("name"), 0.0)).as_matrix()
        cache[link] = rot
        return rot

    for child in by_child:
        orientation(child)
    return axes, {j.get("name"): j for j in joints}


def joint_projection(g1_names, pm_names):
    gpath = REPO / "gear_sonic/data/assets/robot_description/urdf/g1/main.urdf"
    ppath = ASSETS / "pm01_edu.urdf"
    _, gj = urdf_axes(gpath, {})
    pa, pj = urdf_axes(ppath, {})
    pm = lambda kind, side: next(n for n in pm_names if n.endswith(kind + "_" + side))
    b = np.zeros(29)
    # G1's zero-angle forearm points forward; PM01's points down. Match the
    # elbow-to-forearm-joint direction in the sagittal plane before linearizing.
    for side, suffix in [("left", "L"), ("right", "R")]:
        gv = np.fromstring(gj[f"{side}_wrist_roll_joint"].find("origin").get("xyz"), sep=" ")
        pv = np.fromstring(pj[pm("ELBOW_YAW", suffix)].find("origin").get("xyz"), sep=" ")
        b[g1_names.index(f"{side}_elbow_joint")] = np.arctan2(gv[0], -gv[2]) - np.arctan2(
            pv[0], -pv[2]
        )
    ga, _ = urdf_axes(gpath, dict(zip(g1_names, b)))
    matrix = np.zeros((29, 24))
    groups = []
    for side, suffix in [("left", "L"), ("right", "R")]:
        for kinds, pkinds in [
            (["hip_pitch", "hip_roll", "hip_yaw"], ["HIP_PITCH", "HIP_ROLL", "HIP_YAW"]),
            (["knee"], ["KNEE_PITCH"]),
            (["ankle_pitch", "ankle_roll"], ["ANKLE_PITCH", "ANKLE_ROLL"]),
            (
                ["shoulder_pitch", "shoulder_roll", "shoulder_yaw"],
                ["SHOULDER_PITCH", "SHOULDER_ROLL", "SHOULDER_YAW"],
            ),
            (["elbow"], ["ELBOW_PITCH"]),
            (["wrist_roll", "wrist_pitch", "wrist_yaw"], ["ELBOW_YAW"]),
        ]:
            groups.append(([f"{side}_{k}_joint" for k in kinds], [pm(k, suffix) for k in pkinds]))
    groups.append((["waist_yaw_joint"], [next(n for n in pm_names if n.endswith("WAIST_YAW"))]))
    for gnames, pnames in groups:
        block = np.linalg.pinv(np.stack([ga[n] for n in gnames], axis=1)) @ np.stack(
            [pa[n] for n in pnames], axis=1
        )
        matrix[np.ix_([g1_names.index(n) for n in gnames], [pm_names.index(n) for n in pnames])] = (
            block
        )
    assert np.linalg.matrix_rank(matrix) == 23  # PM01 head has no source action.
    return matrix, b


def pattern_values(patterns, names, default=0.0):
    result = np.full(len(names), default, dtype=float)
    for i, n in enumerate(names):
        for pattern, value in patterns.items():
            if re.fullmatch(pattern, n):
                result[i] = value
    return result


def make_maps(g1_names, pm_names, dg, dp, sg, sp):
    import torch

    m, b = joint_projection(g1_names, pm_names)
    n = np.linalg.pinv(m)
    action = (n * sg[None, :]) / sp[:, None]
    action_bias = (n @ (dg - b) - dp) / sp
    # Unmatched head starts at its nominal target, then is learned through PPO.
    h = next(i for i, name in enumerate(pm_names) if name.endswith("HEAD_YAW"))
    action_bias[h] = 0
    inverse_action = (m * sp[None, :]) / sg[:, None]
    inverse_bias = (m @ dp + b - dg) / sg
    prop = np.zeros((930, 780))
    prop_b = np.zeros(930)
    gs = ps = 0
    for kind, gd, pd in [
        ("base_ang_vel", 3, 3),
        ("joint_pos", 29, 24),
        ("joint_vel", 29, 24),
        ("actions", 29, 24),
        ("gravity_dir", 3, 3),
    ]:
        block = np.eye(3) if gd == 3 else inverse_action if kind == "actions" else m
        bias = (
            inverse_bias
            if kind == "actions"
            else m @ dp + b - dg
            if kind == "joint_pos"
            else np.zeros(gd)
        )
        for t in range(10):
            prop[gs + t * gd : gs + (t + 1) * gd, ps + t * pd : ps + (t + 1) * pd] = block
            prop_b[gs + t * gd : gs + (t + 1) * gd] = bias
        gs += 10 * gd
        ps += 10 * pd

    # The existing observation first concatenates ALL q frames then ALL v
    # frames, reshapes into ten rows, and appends six orientation values/row.
    def project_reference(x):
        rows = x.reshape(-1, 10, 54)
        raw = rows[:, :, :48].reshape(-1, 480)
        q = raw[:, :240].reshape(-1, 10, 24) @ m.T + b
        v = raw[:, 240:].reshape(-1, 10, 24) @ m.T
        cmd = np.concatenate([q.reshape(-1, 290), v.reshape(-1, 290)], axis=-1).reshape(-1, 10, 58)
        return np.concatenate([cmd, rows[:, :, 48:]], axis=-1).reshape(-1, 640)

    ref_b = project_reference(np.zeros((1, 540)))[0]
    ref = (project_reference(np.eye(540)) - ref_b).T
    return {
        k: torch.tensor(v, dtype=torch.float32)
        for k, v in dict(
            joint=m,
            joint_bias=b,
            inverse_joint=n,
            action=action,
            action_bias=action_bias,
            prop=prop,
            prop_bias=prop_b,
            ref=ref,
            ref_bias=ref_b,
        ).items()
    }
