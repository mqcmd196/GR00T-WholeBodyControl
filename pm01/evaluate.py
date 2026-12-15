"""Closed-loop 500 Hz EngineAI serial-SDK dynamics with a 50 Hz SONIC policy."""

from collections import deque, defaultdict
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import joblib
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp
from omegaconf import OmegaConf
from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot
from pm01.direct_teacher_observations import root_trajectory_features
from pm01.plant import advance
from pm01.paths import CONFIG, SDK, read

EE = ["LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R", "LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R"]


def rot(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def settings():
    return OmegaConf.load(CONFIG / "training.yaml")


def stand_pose(names):
    base = SDK / "assets/config/pm01_edu"
    limbs = OmegaConf.load(base / "model/default.yaml").limbs
    angles = OmegaConf.load(base / "pd_stand/robot.yaml").desired_joint_position
    lookup = {
        key: v
        for limb, pose in zip(limbs, angles, strict=True)
        for key, v in zip(limb.joints, pose, strict=True)
    }
    return np.array([lookup[n] for n in names])


class SDKReferences:
    """Keep the serial simulator's immutable skeleton and meshes across forecasts for the same motion keys."""

    def __init__(self, cfg):
        cmd = cfg.manager_env.commands.motion
        lib_cfg = OmegaConf.create(OmegaConf.to_container(cmd.motion_lib_cfg))
        mapping = read(CONFIG / "ordering.json")
        for key, value in mapping.items():
            if key != "isaaclab_joints":
                lib_cfg[key] = value
        lib_cfg.body_indexes_data = [mapping["isaaclab_joints"].index(key) for key in cmd.body_names]
        lib_cfg.randomize_heading = lib_cfg.adaptive_sampling.enable = False
        self.config = lib_cfg
        self.library = None
        self.keys = None

    def build(self, folder, packed):
        path = folder / "development.pkl"
        joblib.dump(packed, path)
        self.config.motion_file = str(path)
        keys = tuple(packed)
        if self.library is None or keys != self.keys:
            self.library = MotionLibRobot(self.config, len(packed), "cpu")
            self.keys = keys
        else:
            self.library.load_data(str(path))
        return reference_arrays(self.library, packed)


def build_references(cfg, folder, packed):
    return SDKReferences(cfg).build(folder, packed)


def reference_arrays(lib,packed):
    lib.load_all_motions()
    refs = {}
    assert set(lib.curr_motion_keys) == set(packed)
    for index, key in enumerate(lib.curr_motion_keys):
        n = int(lib.get_time_step_total(torch.tensor([index]))[0])
        t = torch.arange(n)
        ids = torch.full_like(t, index)
        ref = {
            name: getattr(lib, "get_" + name)(ids, t).numpy()
            for name in (
                "dof_pos",
                "dof_vel",
                "body_pos_w",
                "body_quat_w",
                "body_ang_vel_w",
                "body_lin_vel_w",
                "root_pos_w",
                "root_quat_w",
            )
        }
        future = (t[:, None] + 5 * torch.arange(10)).clamp(max=n - 1)
        ref["future"] = future.numpy()
        ref["root_features"] = (
            root_trajectory_features(
                torch.tensor(ref["root_pos_w"])[future], torch.tensor(ref["root_quat_w"])[future]
            )
            .flatten(1)
            .numpy()
        )
        refs[key] = ref
    return refs


class SDKWalk:
    def __init__(self, config):
        self.m = mujoco.MjModel.from_xml_path(str(SDK / "assets/resource/pm01_edu.xml"))
        c = config.algo.config.actor.backbone
        self.names = list(c.joint_names)
        m = self.m
        assert (m.nq, m.nv, m.nu) == (31, 30, 24) and np.isclose(m.opt.timestep, 0.002)
        joints = np.array([m.joint(n).id for n in self.names])
        self.q = m.jnt_qposadr[joints]
        self.dq = m.jnt_dofadr[joints]
        self.act = np.array([m.actuator("motor_" + n).id for n in self.names])
        assert np.array_equal(m.actuator_trnid[self.act, 0], joints) and np.all(
            m.actuator_gear[self.act, 0] == 1
        )
        from pm01.floor_contact_state import SDKContactState

        self.contact_state = SDKContactState(m)
        self.base = m.body("LINK_BASE").id
        self.ee = [m.body(n).id for n in EE]
        self.ee_ref = [list(config.manager_env.commands.motion.body_names).index(n) for n in EE]
        self.offset, self.scale = np.array(c.action_offset), np.array(c.action_scale)
        kind = [name[4:].removesuffix("_L").removesuffix("_R") for name in self.names]
        self.kp = np.array(
            [
                {
                    "HIP_PITCH": 110,
                    "HIP_ROLL": 70,
                    "HIP_YAW": 70,
                    "KNEE_PITCH": 110,
                    "ANKLE_PITCH": 30,
                    "ANKLE_ROLL": 30,
                    "HEAD_YAW": 10,
                }.get(k, 50)
                for k in kind
            ]
        )
        self.kd = np.array(
            [
                {
                    "HIP_PITCH": 5,
                    "HIP_ROLL": 3,
                    "HIP_YAW": 3,
                    "KNEE_PITCH": 5,
                    "WAIST_YAW": 3,
                    "HEAD_YAW": 1,
                }.get(k, 0.3)
                for k in kind
            ]
        )

    def init(self, ref):
        d = mujoco.MjData(self.m)
        d.qpos[:3] = ref["root_pos_w"][0]
        d.qpos[3:7] = ref["root_quat_w"][0]
        d.qpos[self.q] = ref["dof_pos"][0]
        d.qvel[:3] = ref["body_lin_vel_w"][0, 0]
        d.qvel[3:6] = rot(d.qpos[3:7]).inv().apply(ref["body_ang_vel_w"][0, 0])
        d.qvel[self.dq] = ref["dof_vel"][0]
        mujoco.mj_forward(self.m, d)
        return d

    def observations(self, d, ref, t, previous, hist):
        inverse = rot(d.xquat[self.base]).inv()
        parts = [
            d.qvel[3:6],
            d.qpos[self.q] - self.offset,
            d.qvel[self.dq],
            previous,
            inverse.apply([0, 0, -1]),
        ]
        for h, p in zip(hist, parts):
            if not h:
                h.extend([p.copy()] * 9)
            h.append(p.copy())
        prop = np.concatenate([np.asarray(h).ravel() for h in hist])
        token = self.reference_token(ref, t, inverse)
        assert prop.shape == (780,) and token.shape == (631,)
        return {
            k: torch.from_numpy(v.astype(np.float32)).reshape(1, 1, -1)
            for k, v in [("actor_obs", prop), ("tokenizer", token),
                         ("measured_pelvis_vertical", np.array([d.xpos[self.base, 2], d.qvel[2]])),
                         ("measured_contact_loads", self.contact_state.fractions(self.m, d).clip(-2, 2))]
        }

    def reference_token(self, ref, t, inverse):
        f = ref["future"][t]
        orient = (inverse * rot(ref["root_quat_w"][f])).as_matrix()[:, :, :2].ravel()
        return np.concatenate(
            (
                [1.0],
                ref["dof_pos"][f].ravel(),
                ref["dof_vel"][f].ravel(),
                orient,
                ref["root_features"][t],
            )
        )

    def errors(self, d, ref, t):
        refrot = rot(ref["root_quat_w"][t])
        robotrot = rot(d.xquat[self.base])
        delta = robotrot * refrot.inv()
        # TrackingCommand uses the quaternion Z-twist for foot alignment.
        xyzw = delta.as_quat()
        heading = Rotation.from_quat([0.0, 0.0, xyzw[2], xyzw[3]])
        anchor = d.xpos[self.base].copy()
        anchor[2] = ref["root_pos_w"][t, 2]
        target = heading.apply(ref["body_pos_w"][t, self.ee_ref] - ref["root_pos_w"][t]) + anchor
        err = target - d.xpos[self.ee]
        return dict(
            anchor_pos=abs(anchor[2] - d.xpos[self.base, 2]),
            anchor_ori_full=delta.magnitude() ** 2,
            ee_body_pos=np.abs(err[:, 2]).max(),
            foot_pos_xyz=np.linalg.norm(err[:2], axis=1).max(),
        )


class StationaryStart(SDKWalk):
    def __init__(self, config, neutral):
        super().__init__(config)
        self.neutral = neutral

    def init(self, ref):
        d = super().init(ref)
        d.qvel[:] = 0.0
        if self.neutral:
            d.qpos[self.q] = self.offset
            direction = rot(ref["root_quat_w"][0]).apply([1, 0, 0])
            yaw = np.arctan2(direction[1], direction[0])
            d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            mujoco.mj_forward(self.m, d)
            ground = np.flatnonzero(self.m.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE))
            assert len(ground) == 1
            foot_bodies = [self.m.body("LINK_FOOT_" + side).id for side in ("L", "R")]
            feet = np.flatnonzero(
                np.isin(self.m.geom_bodyid, foot_bodies) & (self.m.geom_contype != 0)
            )
            assert len(feet) >= 2

            def distances():
                return [
                    mujoco.mj_geomDistance(self.m, d, int(ground[0]), int(g), 2.0, None)
                    for g in feet
                ]

            d.qpos[2] -= min(distances())
            mujoco.mj_forward(self.m, d)
            assert abs(min(distances())) < 1e-6
        mujoco.mj_forward(self.m, d)
        return d


FRAMES = 50


def prepare_handover(sim, ref, body_names):
    d = sim.init(ref)
    pose0 = d.qpos.copy()
    pose1 = pose0.copy()
    pose1[:3], pose1[3:7], pose1[sim.q] = (
        ref["root_pos_w"][0],
        ref["root_quat_w"][0],
        ref["dof_pos"][0],
    )
    bodies = [sim.m.body(name).id for name in body_names]
    assert ref["body_pos_w"].shape[1] == len(bodies)
    blend = Slerp([0, 1], rot(np.stack([pose0[3:7], pose1[3:7]])))
    data = defaultdict(list)
    support = []
    nonfloor_penetration = []
    plane = sim.m.geom("floor").id
    feet = np.flatnonzero(
        np.isin(sim.m.geom_bodyid, [sim.m.body("LINK_FOOT_" + s).id for s in ("L", "R")])
        & (sim.m.geom_contype != 0)
    )

    def height():
        return min(mujoco.mj_geomDistance(sim.m, d, plane, int(g), 2.0, None) for g in feet)

    d.qpos[:] = pose1
    mujoco.mj_forward(sim.m, d)
    final_gap = height()
    for t in range(FRAMES):
        u = t / FRAMES
        weight = u * u * (3 - 2 * u)
        d.qpos[:] = (1 - weight) * pose0 + weight * pose1
        d.qpos[3:7] = np.roll(blend(weight).as_quat(), 1)
        mujoco.mj_forward(sim.m, d)
        d.qpos[2] += weight * final_gap - height()
        mujoco.mj_forward(sim.m, d)
        support.append(height())
        nonfloor_penetration.extend(max(0.0, -c.dist) for c in d.contact if plane not in c.geom)
        data["root_pos_w"].append(d.xpos[sim.base].copy())
        data["root_quat_w"].append(d.xquat[sim.base].copy())
        data["body_pos_w"].append(d.xpos[bodies].copy())
        data["body_quat_w"].append(d.xquat[bodies].copy())
        data["dof_pos"].append(d.qpos[sim.q].copy())
    data = {k: np.asarray(v) for k, v in data.items()}
    for pos, vel in [("dof_pos", "dof_vel"), ("body_pos_w", "body_lin_vel_w")]:
        data[vel] = np.gradient(data[pos], 0.02, axis=0)
        data[vel][0] = 0.0
    q = data["body_quat_w"]
    a = rot(q[1:].reshape(-1, 4))
    b = rot(q[:-1].reshape(-1, 4))
    data["body_ang_vel_w"] = np.concatenate(
        [
            np.zeros_like(data["body_pos_w"][:1]),
            (a * b.inv()).as_rotvec().reshape(FRAMES - 1, len(bodies), 3) / 0.02,
        ]
    )
    result = {k: np.concatenate([v.astype(ref[k].dtype), ref[k]]) for k, v in data.items()}
    for k in data:
        assert np.array_equal(result[k][FRAMES:], ref[k])
    n = len(result["dof_pos"])
    future = (torch.arange(n)[:, None] + 5 * torch.arange(10)).clamp(max=n - 1)
    result["root_features"] = (
        root_trajectory_features(
            torch.tensor(result["root_pos_w"])[future], torch.tensor(result["root_quat_w"])[future]
        )
        .flatten(1)
        .numpy()
    )
    result["future"] = future.numpy()
    assert np.array_equal(result["root_features"][FRAMES:], ref["root_features"])
    return result, dict(
        min_floor_gap_m=min(support),
        max_floor_gap_m=max(support),
        max_detected_nonfloor_penetration_m=max(nonfloor_penetration, default=0.0),
    )


class OfficialStand(StationaryStart):
    def __init__(self, cfg, stand):
        super().__init__(cfg, True)
        self.stand = stand

    def init(self, ref):
        # Only the initial pose changes. Observation offsets and PD target offsets stay identical.
        with patch.object(self, "offset", self.stand):
            return super().init(ref)


def with_standing_start(sim, ref, body_names):
    joined, _ = prepare_handover(sim, ref, body_names)
    n = 100
    values = {}
    for name, a in joined.items():
        if name in ("future", "root_features"):
            continue
        hold = np.repeat(a[:1], n, axis=0)
        if "vel" in name:
            hold.fill(0)
        values[name] = np.concatenate((hold, a))
    future = (torch.arange(len(values["dof_pos"]))[:, None] + 5 * torch.arange(10)).clamp(
        max=len(values["dof_pos"]) - 1
    )
    values["future"] = future.numpy()
    values["root_features"] = (
        root_trajectory_features(
            torch.tensor(values["root_pos_w"])[future], torch.tensor(values["root_quat_w"])[future]
        )
        .flatten(1)
        .numpy()
    )
    return values


def simulate(
    sdk,
    cfg,
    actor,
    ref,
    ticks,
    *,
    steps=None,
    record_root=False,
    record_flight=False,
    flight_start=150,
    record_arms=False,
    record_ankles=False,
    reference_for_tick=None,
    measure_tick=False,
    record_posture=False,
    advance_step=None,
    observe_after_failure=False,
):
    advance_step = advance if advance_step is None else advance_step
    terms = cfg.manager_env.terminations
    assert (
        terms.anchor_pos.params.threshold_adaptive and terms.ee_body_pos.params.threshold_adaptive
    )
    data = sdk.init(ref)
    root_xy = [data.qpos[:2].copy()] if record_root else None
    hist = [deque(maxlen=10) for _ in range(5)]
    fifo = deque([data.qpos[sdk.q].copy() for _ in range(ticks)])
    previous = np.zeros(24)
    ema = float(ref["root_pos_w"][0, 2])
    speeds = []
    failure = None
    first_failure_tick = None
    flight = []
    arm_errors = []
    ankle_errors = []
    ankle_z_errors = []
    posture = deque(maxlen=100)
    floor = sdk.m.geom("floor").id
    tick_times = []
    for t in range(len(ref["root_pos_w"][:steps])):
        if measure_tick:
            started = time.perf_counter()
        if reference_for_tick is not None:
            ref = reference_for_tick(t)
        z = ref["root_pos_w"][t, 2]
        ema = 0.9 * ema + 0.1 * float(z)
        obs = sdk.observations(data, ref, t, previous, hist)
        previous = (
            (actor.at(obs, ref, t, data, sdk) if hasattr(actor, "at") else actor(obs))
            .reshape(-1)
            .numpy()
            .clip(-20, 20)
        )
        assert np.isfinite(previous).all()
        advance_step(sdk, data, previous, fifo)
        if record_posture:
            axes = data.xmat[sdk.base]
            posture.append((float(data.xpos[sdk.base, 2]), float(np.arctan2(axes[3], axes[0]))))
        if record_root:
            root_xy.append(data.qpos[:2].copy())
        speeds.append(data.qvel[:2].copy())
        if record_flight and flight_start <= t < flight_start + 300:
            flight.append(
                not any(c.dist <= 0 and floor in (c.geom1, c.geom2) for c in data.contact)
            )
        if record_arms or record_ankles:
            # Compare link origins in the two pelvis heading frames, keeping vertical in world coordinates.
            base_rot = rot(data.xquat[sdk.base]).as_matrix()
            ref_rot = rot(ref["root_quat_w"][t]).as_matrix()
            delta = np.arctan2(base_rot[1, 0], base_rot[0, 0]) - np.arctan2(ref_rot[1, 0], ref_rot[0, 0])
            align = Rotation.from_euler("z", delta)
            target = ref["body_pos_w"][t, sdk.ee_ref] - ref["root_pos_w"][t]
            actual = data.xpos[sdk.ee] - data.xpos[sdk.base]
            diff = actual - align.apply(target)
            if record_arms:
                arm_errors.append(float(np.mean(np.sum(diff[2:] ** 2, axis=-1))))
            if record_ankles:
                ankle_errors.append(np.sum(diff[:2] ** 2, axis=-1).tolist())
                ankle_z_errors.append((data.xpos[sdk.ee[:2], 2] - ref["body_pos_w"][t, sdk.ee_ref[:2], 2]).tolist())
        measured = sdk.errors(data, ref, t)
        reasons = []
        for name, error in measured.items():
            params = terms[name].params
            low = params.get("threshold_adaptive", False) and ema < params.root_height_threshold
            if error > (params.down_threshold if low else params.threshold):
                reasons.append(name)
        if measure_tick:
            tick_times.append(time.perf_counter() - started)
        if reasons and failure is None:
            bodies = set()
            for contact in data.contact:
                if contact.dist <= 0 and floor in (contact.geom1, contact.geom2):
                    other = contact.geom2 if contact.geom1 == floor else contact.geom1
                    bodies.add(sdk.m.body(sdk.m.geom_bodyid[other]).name)
            failure = dict(
                reasons=reasons,
                errors=measured,
                reference_z=float(z),
                smoothed_z=ema,
                robot_z=float(data.xpos[sdk.base, 2]),
                floor_contacts=sorted(bodies),
            )
            first_failure_tick = t + 1
            if not observe_after_failure:
                break
    result = dict(
        velocity_xy_m_s=np.asarray(speeds).tolist(),
        completed=failure is None,
        survival_s=(first_failure_tick or t + 1) * 0.02,
        first_failure=failure,
    )
    if observe_after_failure:
        result["simulated_ticks"] = t + 1
    if record_posture:
        heights, yaws = np.asarray(posture).T
        result["final_mean_root_height_m"] = float(heights.mean())
        result["final_mean_facing_rad"] = float(np.angle(np.exp(1j * yaws).mean()))
        result["posture_window_s"] = len(posture) / 50
    if measure_tick:
        result["control_wall_s"] = tick_times
    if record_ankles:
        result["ankle_squared_error_m2"] = ankle_errors
        result["ankle_world_height_error_m"] = ankle_z_errors
    if record_arms:
        result["distal_arm_squared_error_m2"] = arm_errors
    if record_flight:
        result["flight_fraction_3_9s"] = float(np.mean(flight)) if len(flight) == 300 else None
    if record_root:
        result["root_xy_m"] = np.asarray(root_xy).tolist()
    return result


def standing_motion(item, key):
    cfg = settings()
    with tempfile.TemporaryDirectory() as tmp:
        ref = build_references(cfg, Path(tmp), {key: item})[key]
    sdk = SDKWalk(cfg)
    joined = with_standing_start(
        OfficialStand(cfg, stand_pose(sdk.names)), ref, cfg.manager_env.commands.motion.body_names
    )
    order = np.argsort(sdk.q)
    q = joined["dof_pos"][:150, order]
    np.testing.assert_allclose(item["dof"], ref["dof_pos"][:, order], atol=5e-5)
    quat = joined["root_quat_w"][:150]
    pose = np.concatenate(
        [rot(quat).as_rotvec()[:, None, :], q[:, :, None] * sdk.m.jnt_axis[1:]], axis=1
    )
    prefix = dict(root_trans_offset=joined["root_pos_w"][:150], root_rot=quat, dof=q, pose_aa=pose)
    return dict(
        fps=50, **{k: np.concatenate([v.astype(item[k].dtype), item[k]]) for k, v in prefix.items()}
    )


@torch.inference_mode()
def evaluate(actor, packed, *, include_start=True):
    cfg = settings()
    sdk = SDKWalk(cfg)
    start = OfficialStand(cfg, stand_pose(sdk.names))
    base = SDK / "assets/config/pm01_edu"
    clamp = OmegaConf.load(
        base / "joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    nominal = sdk.kd.copy()
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), packed)
    for name, ref in refs.items():
        cases = [("reference", sdk, ref)]
        if include_start and name.startswith("walk"):
            cases.append(
                (
                    "official_stand",
                    start,
                    with_standing_start(start, ref, cfg.manager_env.commands.motion.body_names),
                )
            )
        for mode, sim, trajectory in cases:
            for gains, kd in [("nominal", nominal), ("sdk", nominal.clip(*clamp))]:
                sim.kd = kd
                for tick in range(3):
                    result = simulate(sim, cfg, actor, trajectory, tick)
                    speeds = np.asarray(result.pop("velocity_xy_m_s"))
                    result["mean_horizontal_speed_m_s"] = float(
                        np.linalg.norm(speeds, axis=1).mean()
                    )
                    results.append(
                        dict(clip=name, start=mode, damping=gains, delay_ms=tick * 20, **result)
                    )
    return results
