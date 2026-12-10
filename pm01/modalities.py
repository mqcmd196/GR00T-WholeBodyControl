"""Public SONIC SMPL and three-point VR encoders driving the PM01 decoder."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from pm01.paths import ASSETS


def array(value, shape):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {shape}, got {value.shape}")
    return value


def orientations(q):
    q = np.asarray(q)
    if not np.isfinite(q).all() or np.any(np.abs(np.linalg.norm(q, axis=-1) - 1) > 0.002):
        raise ValueError("Expected unit wxyz quaternion(s)")
    return Rotation.from_quat(q, scalar_first=True)


def relative_6d(root_wxyz, target_wxyz):
    r = orientations(root_wxyz).inv() * orientations(target_wxyz)
    return r.as_matrix()[..., :2].reshape(-1, 6)


def smpl_features(local_joints, root_wxyz, robot_wxyz, wrists=None):
    joints = array(local_joints, (10, 24, 3)).reshape(10, 72)
    ori = relative_6d(robot_wxyz, array(root_wxyz, (10, 4)))
    wrist = np.zeros((10, 6), "f") if wrists is None else array(wrists, (10, 6))
    return np.concatenate((joints, ori, wrist), axis=1).ravel().astype("f")


def vr_features(position, rotation, root_wxyz, robot_wxyz, lower_q, lower_dq):
    pos = array(position, (3, 3))
    quat = array(rotation, (3, 4))
    orientations(quat)
    return np.concatenate(
        (
            array(lower_q, (10, 12)).ravel(),
            array(lower_dq, (10, 12)).ravel(),
            pos.ravel(),
            quat.ravel(),
            relative_6d(robot_wxyz, root_wxyz).ravel(),
        )
    ).astype("f")


def smpl_axis_angle(pose):
    """Convert raw SMPL-24 axis angles (Y up, radians) with the released neutral skeleton."""
    from gear_sonic.trl.utils.torch_transform import compute_human_joints
    from pm01.paths import REPO

    pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim == 3 and pose.shape[1:] == (24, 3):
        pose = pose.reshape(len(pose), 72)
    if pose.ndim != 2 or pose.shape[1] != 72 or not np.isfinite(pose).all():
        raise ValueError("Expected T x 72 SMPL axis angles")
    up = Rotation.from_euler("x", 90, degrees=True)
    root = up * Rotation.from_rotvec(pose[:, :3])
    global_aa = torch.tensor(root.as_rotvec(), dtype=torch.float32)
    with torch.no_grad():
        joints = compute_human_joints(
            torch.from_numpy(pose[:, 3:66]),
            global_aa,
            str(REPO / "gear_sonic/data/human/human_joints_info.pkl"),
        ).numpy()
    root = root * Rotation.from_quat([0.5, 0.5, 0.5, 0.5]).inv()
    local = np.einsum("nij,nkj->nki", root.inv().as_matrix(), joints - joints[:, :1])
    return local.astype("f"), root.as_quat(scalar_first=True).astype("f")


def human_recording(path):
    """Released BONES SMPL files store pelvis-relative joint offsets in world axes (Z up)."""
    import joblib

    item = joblib.load(path)
    if not np.isclose(item["fps"], 50):
        raise ValueError("BONES SMPL input must be at 50 Hz")
    facing = (
        Rotation.from_euler("x", 90, degrees=True)
        * Rotation.from_rotvec(item["pose_aa"][:, :3])
        * Rotation.from_quat([0.5, 0.5, 0.5, 0.5]).inv()
    )
    joints = np.asarray(item["smpl_joints"])
    if joints.shape != (len(facing), 24, 3):
        raise ValueError("Expected BONES SMPL-24 joints")
    # Keep translation out of the pose features. World-space sensor inputs can use the same transform.
    joints = joints - joints[:, :1]
    local = np.einsum("nij,nkj->nki", facing.inv().as_matrix(), joints)
    return local.astype("f"), facing.as_quat(scalar_first=True).astype("f")


class ModeController(nn.Module):
    def __init__(self, actor, mode):
        super().__init__()
        self.actor = actor.requires_grad_(False).eval()
        self.context = None
        self.mode = mode
        if mode == "headset":
            self.encoder = nn.Sequential(
                nn.Linear(310, 512),
                nn.LayerNorm(512),
                nn.SiLU(),
                nn.Linear(512, 512),
                nn.SiLU(),
                nn.Linear(512, 64),
            )
            return
        name = {"vr": "teleop", "smpl": "smpl"}[mode]
        state = torch.load(
            ASSETS / "g1_policy.pt", map_location="cpu", weights_only=True, mmap=True
        )
        layers = []
        for i in range(0, 9, 2):
            prefix = f"actor_module.encoders.{name}.module.{i}."
            w = state[prefix + "weight"]
            linear = nn.Linear(w.shape[1], w.shape[0])
            linear.load_state_dict({"weight": w, "bias": state[prefix + "bias"]})
            layers.append(linear)
            if i < 8:
                layers.append(nn.SiLU())
        self.encoder = nn.Sequential(*layers)

    def enable_proprioception(self):
        if self.mode != "headset":
            raise ValueError("State conditioning requires a three-tracker controller")
        self.context = nn.Sequential(
            nn.Linear(64 + 78, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 64)
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        self.encoder.requires_grad_(False)

    def load_adapter(self, checkpoint):
        self.encoder.load_state_dict(checkpoint["encoder"])
        if "context" in checkpoint:
            self.enable_proprioception()
            self.context.load_state_dict(checkpoint["context"])

    def forward(self, features, proprio):
        latent = self.encoder(features)
        if self.context is not None:
            # Last sample from each of the five SDK history channels, in training order.
            p = proprio.reshape(-1, 780)
            measured = torch.cat(
                (p[:, 27:30], p[:, 246:270], p[:, 486:510] * 0.1, p[:, 726:750], p[:, -3:]), dim=1
            )
            latent = latent + self.context(torch.cat((latent, measured), dim=1))
        latent = latent.reshape(-1, 2, 32)
        tokens, _ = self.actor.actor_module.quantizer(latent)
        return self.actor.actor_module.forward_with_external_tokens(
            {"actor_obs": proprio.reshape(-1, 1, 780)}, tokens
        ).reshape(-1, 24)


def load_actor(path, *, student=True, env_config=None):
    from pm01.models import build

    state = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    weights = state["policy"] if "policy" in state else state["policy_state_dict"]
    version = weights.get("actor_module.pelvis_state_version")
    if version is not None and version.item() != 1:
        raise ValueError("Unrecognized direct teacher pelvis features")
    heading = weights.get("actor_module.twist_heading_version")
    if heading is not None and heading.item() != 1:
        raise ValueError("Unrecognized direct teacher root heading")
    contact = weights.get("actor_module.contact_load_version")
    if contact is not None and contact.item() != 1:
        raise ValueError("Unknown regional contact observation version")
    actor = build(student, env_config, measured_pelvis=version is not None,
                  twist_heading=heading is not None, contact_loads=contact is not None)
    actor.load_state_dict(weights, strict=True)
    if "arm_tracking" in state:
        if not student:
            raise ValueError("Wrist-height tracking requires a robot-reference SONIC actor")
        from pm01.arm_tracking import ArmHeight, ArmPolicy

        parameters = state["arm_tracking"]
        actor = ArmPolicy(actor, ArmHeight(parameters["geometry"], parameters["gain"]))
    return actor.eval()


class Replay:
    def __init__(self, controller, mode, packet):
        self.controller, self.mode, self.packet = controller, mode, packet

    def at(self, obs, ref, t, data, sdk):
        p = self.packet
        if self.mode == "headset":
            features = torch.from_numpy(p[min(t, len(p) - 1)])[None]
            return self.controller(features, obs["actor_obs"])
        i = min(t, len(p["root_wxyz"]) - 1)
        root = data.xquat[sdk.base]
        if self.mode == "smpl_stream":
            x = smpl_features(p["local_joints"][i], p["root_wxyz"][i], root)
        elif self.mode == "smpl":
            f = np.minimum(i + np.arange(10), len(p["root_wxyz"]) - 1)
            x = smpl_features(
                p["local_joints"][f],
                p["root_wxyz"][f],
                root,
                p["wrist"][f] if "wrist" in p else None,
            )
        else:
            x = vr_features(
                p["position"][i],
                p["rotation"][i],
                p["root_wxyz"][i],
                root,
                p["lower_q"][i],
                p["lower_dq"][i],
            )
        return self.controller(torch.from_numpy(x)[None], obs["actor_obs"])


def vr_from_g1(qpos, model):
    """Build virtual headset/controller poses with the release's tool offsets and leg ordering."""
    import mujoco

    d = mujoco.MjData(model)
    bodies = [
        model.body(n).id for n in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")
    ]
    offsets = np.array([[0.18, -0.025, 0], [0.18, 0.025, 0], [0, 0, 0.35]])
    pos, rot = [], []
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_forward(model, d)
        base = orientations(q[3:7])
        effectors = orientations(d.xquat[bodies])
        pos.append(base.inv().apply(d.xpos[bodies] + effectors.apply(offsets) - q[:3]))
        rot.append((base.inv() * effectors).as_quat(scalar_first=True))
    f = np.minimum(np.arange(len(qpos))[:, None] + 5 * np.arange(10), len(qpos) - 1)
    return dict(
        position=np.asarray(pos),
        rotation=np.asarray(rot),
        root_wxyz=qpos[:, 3:7],
        lower_q=qpos[:, 7:19][f],
        lower_dq=np.gradient(qpos[:, 7:19], 0.02, axis=0)[f],
    )


class VRCalibration:
    """Calibrate the first standing headset/grip poses against G1's neutral virtual trackers."""

    def __init__(self):
        import mujoco

        from pm01.bones_retarget import G1_XML
        from pm01.paths import CONFIG, read
        from pm01.transfer_projection import pattern_values

        model = mujoco.MjModel.from_xml_path(str(G1_XML))
        q = model.qpos0.copy()
        names = [model.joint(i).name for i in range(1, model.njnt)]
        q[7:] = pattern_values(read(CONFIG / "g1_drive.json")["offset"], names)
        neutral = vr_from_g1(np.tile(q, (2, 1)), model)
        self.targets = neutral["position"][0]
        self.attitude = orientations(neutral["rotation"][0])
        self.legs = neutral["lower_q"][0]
        self.first = None
        self.frame = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])

    def packet(self, position, quaternion, robot_root):
        # OpenXR stage coordinates in metres with XYZW rotations. Order: left grip, right grip, head.
        xyz = self.frame.apply(array(position, (3, 3)))
        xyzw = array(quaternion, (3, 4))
        world = self.frame * orientations(np.roll(xyzw, 1, axis=-1)) * self.frame.inv()
        if self.first is None:
            look = world[2].apply([1, 0, 0])
            self.heading = Rotation.from_euler("z", np.arctan2(look[1], look[0]))
            self.first = xyz.copy()
            self.initial = world
            self.robot_heading = orientations(robot_root)
        local_pos = self.targets + self.heading.inv().apply(xyz - self.first)
        local_rot = self.heading.inv() * world * self.initial.inv() * self.heading * self.attitude
        return dict(
            position=local_pos,
            rotation=local_rot.as_quat(scalar_first=True),
            root_wxyz=self.robot_heading.as_quat(scalar_first=True),
            lower_q=self.legs,
            lower_dq=np.zeros((10, 12)),
        )
