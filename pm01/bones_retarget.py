"""BONES G1 CSV -> calibrated, collision-constrained PM01 references (CPU).

The local linear joint projection is only an IK warm start/posture regularizer.
Targets use nonlinear G1 FK and explicit neutral-frame calibration. Output is
native PM01 qpos, audited at50Hz; no policy success or dynamics claim is made.
"""

from pathlib import Path
import csv
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import mink
from scipy.spatial.transform import Rotation, Slerp
from pm01.multimotion_audit import MotionAudit, read_pm01_mjcf
from pm01.retarget_limits import RecoveringCollisionLimit
from pm01.transfer_projection import joint_projection

from pm01.paths import REPO, ASSETS

G1_XML = REPO / "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
PM_XML = ASSETS / "pm01_edu.xml"


class VertexFloorLimit(mink.Limit):
    """Signed plane-height Jacobians also remain well-defined below the floor.

    Plane/mesh distance witnesses change side in penetration; the generic
    contact-normal damper oscillated on real walk clips. Use actual convex-hull
    support points instead. All near-floor vertices get a constraint, so a
    change of the lowest vertex cannot silently remove a necessary bound.
    """

    def __init__(self, model, audit):
        self.model = model
        self.vertices = audit.vertices
        self.primitives = audit.primitives

    def points(self, data):
        m = self.model
        for g, vertices in self.vertices.items():
            yield g, vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        for g in self.primitives:
            R = data.geom_xmat[g].reshape(3, 3)
            row = R[2]
            size = m.geom_size[g]
            typ = int(m.geom_type[g])
            if typ == 2:
                point = data.geom_xpos[g] - np.array([0.0, 0.0, size[0]])
            elif typ == 6:
                point = data.geom_xpos[g] + R @ (-np.sign(row) * size)
            else:
                local = np.zeros(3)
                n = np.linalg.norm(row[:2])
                if n > 1e-12:
                    local[:2] = -size[0] * row[:2] / n
                local[2] = -size[1] * np.sign(row[2])
                point = data.geom_xpos[g] + R @ local
            yield g, point[None]

    def minimum(self, data):
        return min(float(p[:, 2].min()) for _, p in self.points(data))

    def compute_qp_inequalities(self, configuration, dt):
        from mink.limits.limit import Constraint

        rows = []
        bounds = []
        jac = np.zeros((3, self.model.nv))
        for g, points in self.points(configuration.data):
            for point in points[points[:, 2] < 0.04]:
                mujoco.mj_jac(
                    self.model, configuration.data, jac, None, point, int(self.model.geom_bodyid[g])
                )
                rows.append(-jac[2].copy())
                bounds.append(0.85 * (point[2] - 0.002))
        if not rows:
            return Constraint()
        return Constraint(G=np.asarray(rows), h=np.asarray(bounds))


def load_csv(path, joint_names):
    with Path(path).open(newline="") as f:
        reader = csv.reader(f)
        names = next(reader)
        values = np.asarray(list(reader), dtype=np.float64)
    assert values.ndim == 2 and len(values) >= 121 and np.isfinite(values).all()
    assert len(set(names)) == len(names)
    lookup = {n: i for i, n in enumerate(names)}
    frames = values[:, lookup["Frame"]]
    assert np.array_equal(frames, np.arange(len(values))), (
        "Missing or irregular source frame indices"
    )
    cols = [n + "_dof" for n in joint_names]
    assert set(cols) == {n for n in names if n.endswith("_dof")}, "Joint schema mismatch"
    q = np.zeros((len(values), 36))
    q[:, :3] = values[:, [lookup["root_translate" + x] for x in "XYZ"]] / 100.0
    # scipy lower-case xyz is EXTRINSIC xyz. Match upstream execution, not its
    # incorrect "intrinsic" comment; quaternion order here is wxyz for MuJoCo.
    q[:, 3:7] = Rotation.from_euler(
        "xyz", values[:, [lookup["root_rotate" + x] for x in "XYZ"]], degrees=True
    ).as_quat(scalar_first=True)
    q[:, 7:] = np.deg2rad(values[:, [lookup[n] for n in cols]])
    old = np.arange(len(q)) / 120.0
    t = np.arange(int(np.floor(old[-1] * 50)) + 1) / 50.0
    out = np.stack([np.interp(t, old, q[:, j]) for j in range(36)], axis=1)
    out[:, 3:7] = Slerp(old, Rotation.from_quat(q[:, 3:7], scalar_first=True))(t).as_quat(
        scalar_first=True
    )
    return out, dict(
        source_frames=len(q), source_fps=120, fps=50, frames=len(out), duration_s=float(t[-1])
    )


class Retargeter:
    def __init__(self):
        self.g = mujoco.MjModel.from_xml_path(str(G1_XML))
        self.gd = mujoco.MjData(self.g)
        xml = read_pm01_mjcf(PM_XML)
        ET.SubElement(
            xml.getroot().find("worldbody"),
            "geom",
            name="bones_floor",
            type="plane",
            size="20 20 .1",
        )
        self.m = mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
        self.configuration = mink.Configuration(self.m)
        self.audit = MotionAudit()
        self.gnames = [self.g.joint(i).name for i in range(1, self.g.njnt)]
        self.pnames = [self.m.joint(i).name for i in range(1, self.m.njnt)]
        assert self.g.nq == 36 and self.m.nq == 31
        matrix, self.bias = joint_projection(self.gnames, self.pnames)
        self.inverse = np.linalg.pinv(matrix)
        self.pm0 = self.m.qpos0.copy()
        self.pm0[:3] = 0.0
        self.pm0[3:7] = [1, 0, 0, 0]
        self.pm0[7:] = 0.0
        self.configuration.update(self.pm0)
        lows = []
        for geom in self.audit.feet:
            v = self.audit.vertices[geom]
            d = self.configuration.data
            lows.append((v @ d.geom_xmat[geom].reshape(3, 3)[2] + d.geom_xpos[geom, 2]).min())
        self.pm0[2] = -min(lows) + 0.001
        self.configuration.update(self.pm0)
        self.g0 = self.g.qpos0.copy()
        self.g0[:3] = 0.0
        self.g0[3:7] = [1, 0, 0, 0]
        self.g0[7:] = self.bias
        self.gd.qpos[:] = self.g0
        mujoco.mj_forward(self.g, self.gd)
        lows = []
        for i in range(self.g.ngeom):
            if (
                "ankle_roll" not in self.g.body(self.g.geom_bodyid[i]).name
                or not self.g.geom_contype[i]
            ):
                continue
            typ = int(self.g.geom_type[i])
            R = self.gd.geom_xmat[i].reshape(3, 3)
            size = self.g.geom_size[i]
            if typ == 2:
                low = self.gd.geom_xpos[i, 2] - size[0]
            elif typ == 6:
                low = self.gd.geom_xpos[i, 2] - abs(R[2]) @ size
            else:
                raise ValueError(("Unexpected G1 foot collision shape", typ))
            lows.append(low)
        assert lows
        self.g0[2] = -min(lows) + 0.001
        self.gd.qpos[:] = self.g0
        mujoco.mj_forward(self.g, self.gd)
        self.scale = self.pm0[2] / self.g0[2]
        self.pairs = [
            ("LINK_BASE", "pelvis", 10.0, 10.0),
            ("LINK_TORSO_YAW", "torso_link", 5.0, 5.0),
        ]
        for side, suffix in [("left", "L"), ("right", "R")]:
            self.pairs += [
                (f"LINK_HIP_ROLL_{suffix}", f"{side}_hip_roll_link", 5.0, 2.0),
                (f"LINK_KNEE_PITCH_{suffix}", f"{side}_knee_link", 10.0, 2.0),
                (f"LINK_ANKLE_ROLL_{suffix}", f"{side}_ankle_roll_link", 100.0, 10.0),
                (f"LINK_SHOULDER_ROLL_{suffix}", f"{side}_shoulder_roll_link", 5.0, 2.0),
                (f"LINK_ELBOW_PITCH_{suffix}", f"{side}_elbow_link", 10.0, 2.0),
                (f"LINK_ELBOW_YAW_{suffix}", f"{side}_wrist_roll_link", 10.0, 2.0),
            ]
        self.calibration = {}
        self.tasks = []
        for pm, g1, pc, rc in self.pairs:
            pi = self.m.body(pm).id
            gi = self.g.body(g1).id
            dp = self.configuration.data.xpos[pi] - self.pm0[:3]
            dg = self.gd.xpos[gi] - self.g0[:3]
            Rp = self.configuration.data.xmat[pi].reshape(3, 3)
            Rg = self.gd.xmat[gi].reshape(3, 3)
            self.calibration[pm] = (pi, gi, dp - self.scale * dg, Rg.T @ Rp)
            self.tasks.append(
                mink.FrameTask(pm, "body", position_cost=pc, orientation_cost=rc, lm_damping=1.0)
            )
        self.posture = mink.PostureTask(self.m, cost=0.02)
        self.tasks.append(self.posture)
        limits = self.m.jnt_range[1:].copy()
        mid = limits.mean(axis=1, keepdims=True)
        self.m.jnt_range[1:] = mid + 0.9 * (limits - mid)
        geoms = [
            i for i in range(self.m.ngeom) if self.m.geom_contype[i] and self.m.geom_bodyid[i] != 0
        ]
        self.limits = [
            mink.ConfigurationLimit(self.m),
            RecoveringCollisionLimit(
                self.m,
                [(geoms, geoms)],
                gain=0.85,
                minimum_distance_from_collisions=0.002,
                collision_detection_distance=0.04,
            ),
        ]
        self.floor_limit = VertexFloorLimit(self.m, self.audit)
        self.limits.append(self.floor_limit)
        self.velocity_limit = mink.VelocityLimit(
            self.m, {n: float(v) * 0.45 for n, v in zip(self.pnames, self.audit.velocity_limits)}
        )

    def targets(self, gq):
        self.gd.qpos[:] = gq
        mujoco.mj_forward(self.g, self.gd)
        Rroot = Rotation.from_quat(gq[3:7], scalar_first=True).as_matrix()
        root = self.scale * gq[:3]
        result = {}
        for pm, _, _, _ in self.pairs:
            _, gi, offset, cal = self.calibration[pm]
            result[pm] = (
                root + self.scale * (self.gd.xpos[gi] - gq[:3]) + Rroot @ offset,
                self.gd.xmat[gi].reshape(3, 3) @ cal,
            )
        return result

    def set_targets(self, gq):
        targets = self.targets(gq)
        for task, (pm, _, _, _) in zip(self.tasks, self.pairs):
            pos, rot = targets[pm]
            task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rot), pos))
        warm = self.pm0.copy()
        warm[:3] = self.scale * gq[:3]
        warm[3:7] = gq[3:7]
        warm[7:] = np.clip(
            self.inverse @ (gq[7:] - self.bias),
            self.m.jnt_range[1:, 0] + 1e-5,
            self.m.jnt_range[1:, 1] - 1e-5,
        )
        self.posture.set_target(warm)
        return targets, warm

    def solve(self, velocity=True):
        limits = self.limits + ([self.velocity_limit] if velocity else [])
        v = mink.solve_ik(self.configuration, self.tasks, 0.02, "daqp", damping=1e-4, limits=limits)
        self.configuration.integrate_inplace(v, 0.02)

    def convert(self, gq):
        assert len(gq) >= 51 and np.isfinite(gq).all()
        # Only remove a constant horizontal origin; keep the source's timing,
        # root height and trajectory. No per-frame floor snapping.
        gq = gq.copy()
        gq[:, :2] -= gq[0, :2]
        _, warm = self.set_targets(gq[0])
        self.configuration.update(warm)
        for _ in range(50):
            self.solve(velocity=False)
        poses = []
        errors = {name: [] for name, _, _, _ in self.pairs}
        for q in gq:
            target, _ = self.set_targets(q)
            for _ in range(2):
                self.solve()
            for _ in range(8):
                if self.floor_limit.minimum(self.configuration.data) >= -0.0005:
                    break
                self.solve()
            pose = self.configuration.q.copy()
            assert np.isfinite(pose).all()
            poses.append(pose)
            for name, (pos, _) in target.items():
                pi = self.calibration[name][0]
                errors[name].append(float(np.linalg.norm(self.configuration.data.xpos[pi] - pos)))
        poses = np.asarray(poses)
        aa = np.concatenate(
            [
                Rotation.from_quat(poses[:, 3:7], scalar_first=True).as_rotvec()[:, None],
                poses[:, 7:, None] * self.m.jnt_axis[1:],
            ],
            axis=1,
        )
        item = dict(
            root_trans_offset=poses[:, :3].astype(np.float32),
            root_rot=poses[:, 3:7].astype(np.float32),
            dof=poses[:, 7:].astype(np.float32),
            pose_aa=aa.astype(np.float32),
            fps=50,
        )
        audit = self.audit.check(item)
        quality = {
            k: dict(
                mean_m=float(np.mean(v)), p95_m=float(np.percentile(v, 95)), max_m=float(max(v))
            )
            for k, v in errors.items()
        }
        foot = max(quality["LINK_ANKLE_ROLL_" + s]["p95_m"] for s in ("L", "R"))
        wrist = max(quality["LINK_ELBOW_YAW_" + s]["p95_m"] for s in ("L", "R"))
        reasons = list(audit["rejection_reasons"])
        if foot > 0.20:
            reasons.append("foot_target_p95_over20cm")
        if wrist > 0.25:
            reasons.append("wrist_target_p95_over25cm")
        return item, dict(
            accepted=not reasons,
            rejection_reasons=reasons,
            geometry=audit,
            target_errors=quality,
            scale=self.scale,
            frame_mapping="neutral-calibrated nonlinear G1 FK; PM01 native qpos",
            dynamics_feasibility_proven=False,
        )
