"""50 Hz geometry/limit and flat-floor support screening for candidate motions.

This is an offline necessary-condition check, not a dynamics feasibility proof.
Convex hull vertices give the exact same mesh extrema as the original vertices.
"""

from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation, Slerp
from pm01.paths import ASSETS


def read_pm01_mjcf(path):
    """Keep generated mesh paths relative to the MJCF when loading an edited XML string."""
    path = Path(path)
    xml = ET.parse(path)
    for mesh in xml.findall("./asset/mesh[@file]"):
        name = Path(mesh.attrib["file"])
        if not name.is_absolute():
            mesh.set("file", str((path.parent / name).resolve()))
    return xml


class MotionAudit:
    def __init__(self, assets=ASSETS):
        xml = read_pm01_mjcf(assets / "pm01_edu.xml")
        ET.SubElement(
            xml.getroot().find("worldbody"),
            "geom",
            {"name": "audit_floor", "type": "plane", "size": "20 20 .1"},
        )
        self.model = m = mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
        self.data = mujoco.MjData(m)
        self.vertices = {}
        self.primitives = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0 or not m.geom_contype[g]:
                continue
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                assert int(m.geom_type[g]) in (2, 5, 6)
                self.primitives.append(g)
                continue
            mesh = m.geom_dataid[g]
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]].astype(float)
            self.vertices[g] = v[ConvexHull(v).vertices]
        self.feet = [
            next(g for g in self.vertices if m.geom_bodyid[g] == m.body("LINK_ANKLE_ROLL_" + s).id)
            for s in ("L", "R")
        ]
        u = ET.parse(assets / "pm01_edu.urdf").getroot()
        limits = {
            j.get("name"): float(j.find("limit").get("velocity"))
            for j in u.findall("joint")
            if j.get("type") != "fixed"
        }
        self.velocity_limits = np.array([limits[m.joint(i + 1).name] for i in range(24)])

    def floor_heights(self, poses, contacts=None):
        """Exact support heights over a batch of poses on the original collision geometry."""
        m, d = self.model, self.data
        low = np.full((len(poses), m.ngeom), np.inf)
        rows = np.empty((len(poses), m.ngeom, 3))
        z = np.empty(low.shape)
        for f, pose in enumerate(poses):
            d.qpos[:] = pose
            if contacts is None:
                mujoco.mj_kinematics(m, d)
            else:
                mujoco.mj_fwdPosition(m, d)
                for c in d.contact:
                    if c.dist < -0.001:
                        pair = " / ".join(sorted(m.body(m.geom_bodyid[g]).name or "world" for g in c.geom))
                        contacts[pair].append((f, float(c.dist)))
            rows[f] = d.geom_xmat[:, 6:9]
            z[f] = d.geom_xpos[:, 2]
        for g, v in self.vertices.items():
            low[:, g] = z[:, g] + (rows[:, g] @ v.T).min(axis=1)
        for g in self.primitives:
            row, size, kind = rows[:, g], m.geom_size[g], m.geom_type[g]
            support = (
                size[0]
                if kind == 2
                else (
                    abs(row) @ size
                    if kind == 6
                    else size[0] * np.linalg.norm(row[:, :2], axis=1) + size[1] * abs(row[:, 2])
                )
            )
            low[:, g] = z[:, g] - support
        return low

    def check(self, item):
        m, d = self.model, self.data
        q = np.concatenate([item["root_trans_offset"], item["root_rot"], item["dof"]], axis=1)
        if item["fps"] == 50:
            poses = q
        else:
            old = np.arange(len(q)) / item["fps"]
            times = np.arange(0, old[-1], 0.02)
            poses = np.stack([np.interp(times, old, q[:, j]) for j in range(q.shape[1])], axis=-1)
            poses[:, 3:7] = Slerp(old, Rotation.from_quat(q[:, 3:7], scalar_first=True))(times).as_quat(
                scalar_first=True
            )
        contacts = defaultdict(list)
        low = self.floor_heights(poses, contacts)
        bottom = low.min(axis=1)
        foot = low[:, self.feet]
        velocity = np.diff(poses[:, 7:], axis=0) * 50
        limits = m.jnt_range[1:]
        mid = limits.mean(axis=1)
        soft = mid[:, None] + 0.9 * (limits - mid[:, None])
        clamp = np.maximum(soft[:, 0] - poses[:, 7:], 0) + np.maximum(poses[:, 7:] - soft[:, 1], 0)
        ratio = float((np.abs(velocity) / self.velocity_limits).max())
        # Long near-constant-height floating segments need support geometry not
        # present in our plane scene. Short ballistic jumps remain candidates.
        z = poses[:, 2]
        dz = np.gradient(z, 0.02)
        ddz = np.gradient(dz, 0.02)
        hovering = (bottom > 0.04) & (np.abs(dz) < 0.15) & (np.abs(ddz) < 2.0)
        longest = run = 0
        for v in hovering:
            run = run + 1 if v else 0
            longest = max(longest, run)
        geometric = bool(not contacts and clamp.max() < 0.001 and ratio <= 1 and foot.min() >= -0.001)
        reasons = []
        if contacts:
            reasons.append("penetration_over_1mm")
        if clamp.max() >= 0.001:
            reasons.append("soft_joint_limit")
        if ratio > 1:
            reasons.append("joint_velocity_limit")
        if foot.min() < -0.001:
            reasons.append("foot_below_floor")
        if longest * 0.02 >= 0.5:
            reasons.append("unsupported_stationary_airborne_segment")
        return dict(
            frames=len(poses),
            fps=50,
            geometric_pass_1mm_tolerance=geometric,
            accepted=not reasons,
            rejection_reasons=reasons,
            joint_max_velocity_limit_ratio=ratio,
            joint_max_velocity_rad_s=float(np.abs(velocity).max()),
            soft_limit_clamp_max_rad=float(clamp.max()),
            foot_mesh_bottom_z_min_m=foot.min(axis=0).tolist(),
            foot_mesh_bottom_z_max_m=foot.max(axis=0).tolist(),
            both_feet_over_3cm_fraction=float((foot.min(axis=1) > 0.03).mean()),
            all_body_over_4cm_fraction=float((bottom > 0.04).mean()),
            longest_stationary_airborne_s=longest * 0.02,
            penetrations={
                p: dict(frames=len(v), min_distance_m=min(d for _, d in v)) for p, v in contacts.items()
            },
        )
