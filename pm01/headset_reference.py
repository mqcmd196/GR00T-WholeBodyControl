"""Learn a PM01 reference from buffered head and hand poses on paired training subjects."""

import argparse
from collections import deque
import csv
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from pm01.headset import HISTORY, TO_ROBOT, measurements

PREVIEW = 9
OFFSETS = HISTORY + PREVIEW
LONG_OFFSETS = np.r_[[-99, -84, -69, -54, -42, -33, -24], OFFSETS]


def tracker_recording(q, model, ankles=False):
    """Extract world-space head and hand sensors, optionally including the two ankle trackers."""
    import mujoco

    data = mujoco.MjData(model)
    bodies = [model.body(n).id for n in ("left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")]
    offsets = np.array([[0.18, -0.025, 0], [0.18, 0.025, 0], [0, 0, 0.35]])
    if ankles:
        bodies.extend(model.body(side + "_ankle_roll_link").id for side in ("left", "right"))
        offsets = np.vstack([offsets, np.zeros((2, 3))])
    xyz = np.empty((len(q), len(bodies), 3))
    quat = np.empty((len(q), len(bodies), 4))
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        xyz[i] = data.xpos[bodies] + np.einsum("nij,nj->ni", data.xmat[bodies].reshape(-1, 3, 3), offsets)
        quat[i] = data.xquat[bodies][:, [1, 2, 3, 0]]
    return xyz, quat


def validated_poses(xyz, quat, ankle_valid=None):
    """Ignore only explicitly untracked ankles; every tracked pose must be finite."""
    xyz = np.asarray(xyz, dtype=float)
    quat = np.asarray(quat, dtype=float)
    if xyz.ndim != 3 or xyz.shape[1:] not in ((3, 3), (5, 3)) or quat.shape != (*xyz.shape[:2], 4):
        raise ValueError("Expected a position and orientation for each tracker")
    if ankle_valid is not None:
        valid = np.asarray(ankle_valid)
        if xyz.shape[1] != 5 or valid.dtype != bool or valid.shape != (len(xyz), 2):
            raise ValueError("Supply two boolean ankle_valid flags for each five-point frame")
        xyz = xyz.copy()
        quat = quat.copy()
        xyz[:, 3:][~valid] = 0.0
        quat[:, 3:][~valid] = [0, 0, 0, 1]
    if not np.isfinite(xyz).all() or not np.isfinite(quat).all() or (np.linalg.norm(quat, axis=-1) < 1e-9).any():
        raise ValueError("A measured tracker has an invalid pose")
    return xyz, quat


def tracker_measurements(xyz, quat, previous=None, ankle_valid=None):
    xyz, quat = validated_poses(xyz, quat, ankle_valid)
    frame, previous = measurements(xyz[:, :3], quat[:, :3], previous)
    if xyz.shape[1] == 5:
        yaw = head_yaw(quat[:, 2])
        heading = Rotation.from_euler("z", np.repeat(-yaw, 2))
        feet = xyz[:, 3:].copy()
        feet[:, :, :2] -= xyz[:, 2:3, :2]
        local = heading.apply(feet.reshape(-1, 3)).reshape(len(xyz), 6)
        axes = (
            (heading * Rotation.from_quat(quat[:, 3:].reshape(-1, 4))).as_matrix()[:, :, :2].reshape(len(xyz), 12)
        )
        if ankle_valid is not None:
            valid = np.asarray(ankle_valid, dtype=bool)
            if valid.shape != (len(xyz), 2):
                raise ValueError("Expected one validity flag per ankle and frame")
            local = np.where(np.repeat(valid, 3, axis=1), local, 0)
            axes = np.where(np.repeat(valid, 6, axis=1), axes, 0)
        frame = np.column_stack([frame, local, axes]).astype("f")
    return frame, previous


def features(xyz, quat, offsets=OFFSETS, ankle_valid=None):
    frame, _ = tracker_measurements(xyz, quat, ankle_valid=ankle_valid)
    return frame[np.clip(np.arange(len(frame))[:, None] + offsets, 0, len(frame) - 1)].reshape(len(frame), -1)


def head_yaw(quat):
    direction = Rotation.from_quat(quat).apply([1.0, 0.0, 0.0])
    return np.arctan2(direction[..., 1], direction[..., 0])


def buffered_packets(
    packets, scale=1.0, *, ankles=False, offsets=OFFSETS, hold_planted=False, allow_ankle_disconnect=False
):
    """Yield frame t after at most nine subsequent packets; repeat the endpoint on EOF."""
    if hold_planted and not ankles:
        raise ValueError("A planted-ankle hold requires five trackers")
    if allow_ankle_disconnect and not ankles:
        raise ValueError("Switching ankle availability requires a five-point tracker")
    from pm01.planted_tracker import PlantedAnkles

    hold = PlantedAnkles() if hold_planted else None
    preview = int(offsets[-1])
    if preview < 0 or offsets[0] > 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError("Tracker offsets must span frame zero in ascending order")
    window = deque(maxlen=int(offsets[-1] - offsets[0] + 1))
    pending = deque()
    previous = None

    def take(latest):
        packet, yaw = pending.popleft()
        x = np.asarray(window)[offsets - offsets[0]].ravel()
        return {**packet, "tracker_features": x, "tracker_yaw": yaw, "latest_input_frame": latest}

    for i, packet in enumerate(packets):
        if packet["frame"] != i:
            raise ValueError("Expected contiguous 50 Hz tracker packets starting at zero")
        valid = packet.get("ankle_valid")
        positions, rotations = packet["openxr_position"], packet["openxr_xyzw"]
        if allow_ankle_disconnect and np.shape(positions) == (3, 3):
            if valid is not None:
                flags = np.asarray(valid)
                if flags.dtype != bool or flags.shape != (2,) or flags.any():
                    raise ValueError("A three-pose packet cannot mark an ankle as tracked")
            if np.shape(rotations) != (3, 4):
                raise ValueError("Expected three matching tracker orientations")
            valid = [False, False]
            positions = np.vstack([positions, np.zeros((2, 3))])
            rotations = np.vstack([rotations, np.tile([0, 0, 0, 1], (2, 1))])
        elif allow_ankle_disconnect and np.shape(positions) == (4, 3):
            flags = np.asarray(valid)
            if flags.shape != (2,) or flags.dtype != bool or flags.sum() != 1:
                raise ValueError("A four-pose packet must identify the one tracked ankle using ankle_valid")
            if np.shape(rotations) != (4, 4):
                raise ValueError("Expected four matching tracker orientations")
            missing = 3 if not flags[0] else 4
            positions = np.insert(positions, missing, [0, 0, 0], axis=0)
            rotations = np.insert(rotations, missing, [0, 0, 0, 1], axis=0)
        flags = None if valid is None else [valid]
        xyz, rot = validated_poses([positions], [rotations], flags)
        xyz = TO_ROBOT.apply(xyz[0]) * scale
        rot = (TO_ROBOT * Rotation.from_quat(rot[0]) * TO_ROBOT.inv()).as_quat()
        if xyz.shape != (5 if ankles else 3, 3):
            raise ValueError(
                "Unexpected tracker count. Supply left hand, right hand, head, then both ankles if required."
            )
        if hold is not None:
            xyz, rot, effective = hold.update(xyz, rot, valid)
            flags = effective[None]
        v, previous = tracker_measurements(xyz[None], rot[None], previous, flags)
        if not window:
            window.extend([v[0]] * (window.maxlen - 1))
        window.append(v[0])
        pending.append((packet, head_yaw(rot[2])))
        if len(pending) > preview:
            yield take(i)
    if pending:
        for virtual_tick in range(i + 1, i + preview + 1):
            window.append(window[-1])
            if virtual_tick >= preview:
                yield take(i)


class ReferenceFit(nn.Module):
    def __init__(self, input_size=310):
        super().__init__()
        self.ankles = input_size == 490
        self.offsets = LONG_OFFSETS if input_size == len(LONG_OFFSETS) * 31 else OFFSETS
        self.net = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.Linear(512, 630),
        )
        for name, size in (("x_mean", input_size), ("x_scale", input_size), ("y_mean", 630), ("y_scale", 630)):
            self.register_buffer(name, torch.zeros(size) if name.endswith("mean") else torch.ones(size))

    def forward(self, x):
        return self.net(((x - self.x_mean) / self.x_scale).clamp(-8, 8)) * self.y_scale + self.y_mean

    @staticmethod
    def command(prediction, yaw, base, prop, actor):
        p = prediction.detach().cpu().numpy().reshape(10, 63)
        # Rotate predicted root axes from tracker heading into the measured robot frame.
        orient = Rotation.from_quat(base, scalar_first=True).inv() * Rotation.from_euler("z", yaw)
        cols = p[:, 48:54].reshape(10, 3, 2)
        rotated = np.einsum("ij,njk->nik", orient.as_matrix(), cols)
        token = np.concatenate(
            ([1.0], p[:, :24].ravel(), p[:, 24:48].ravel(), rotated.ravel(), p[:, 54:].ravel())
        ).astype("f")
        return actor({"tokenizer": torch.from_numpy(token).reshape(1, 1, 631), "actor_obs": prop})


class AnkleFallback(nn.Module):
    """Use the head-and-hands estimator during a simultaneous loss of both ankles."""

    command = staticmethod(ReferenceFit.command)

    def __init__(self, five, three):
        super().__init__()
        if not five.ankles or three.ankles or not np.array_equal(five.offsets, three.offsets):
            raise ValueError("Expected five- and three-tracker weights with identical sensor windows")
        if five.command is not self.command or three.command is not self.command:
            raise ValueError("Both estimators must produce the same robot reference representation")
        self.five, self.three = five, three
        self.offsets, self.ankles = five.offsets, True

    def forward(self, sensors):
        frames = sensors.reshape(len(sensors), len(self.offsets), 49)
        # A tracked ankle always contributes two unit orientation axes. Both absent axes are zeroed.
        both_missing = (frames[:, -4:, 37:] == 0).all(dim=-1)
        weight = both_missing.to(sensors.dtype).mean(dim=-1, keepdim=True)
        prediction = self.five(sensors)
        active = weight[:, 0] > 0
        if active.any():
            subset = frames[active, :, :31].flatten(1)
            inferred = self.three(subset)
            prediction = prediction.clone()
            prediction[active] = torch.lerp(prediction[active], inferred, weight[active])
        return prediction


class ReferenceReplay:
    def __init__(self, actor, model, xyz, rotations, ankle_valid=None, *, hold_planted=False):
        self.filled_ankle_frames = [0, 0]
        if hold_planted:
            from pm01.planted_tracker import PlantedAnkles

            if not model.ankles:
                raise ValueError("A planted-ankle hold requires five trackers")
            xyz, rotations = validated_poses(xyz, rotations, ankle_valid)
            flags = np.ones((len(xyz), 2), dtype=bool) if ankle_valid is None else ankle_valid
            hold = PlantedAnkles()
            processed = [hold.update(p, q, v) for p, q, v in zip(xyz, rotations, flags, strict=True)]
            xyz, rotations, ankle_valid = map(np.stack, zip(*processed, strict=True))
            self.filled_ankle_frames = hold.filled.copy()
        self.actor = actor
        self.model = model
        with torch.inference_mode():
            self.predictions = model(
                torch.from_numpy(features(xyz, rotations, getattr(model, "offsets", OFFSETS), ankle_valid))
            )
        self.headings = head_yaw(rotations[:, 2])

    def at(self, obs, ref, t, data, sdk):
        i = min(t, len(self.headings) - 1)
        return self.model.command(
            self.predictions[i],
            self.headings[i],
            data.xquat[sdk.base],
            obs["actor_obs"],
            self.actor,
        )


def fit(a):
    import mujoco
    import wandb
    from omegaconf import OmegaConf
    from pm01.bones_retarget import G1_XML, load_csv
    from pm01.direct_teacher_observations import root_trajectory_features
    from pm01.paths import ASSETS, CONFIG, digest, read, write

    torch.manual_seed(71)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(71)
    cfg = OmegaConf.load(CONFIG / "training.yaml")
    native = read(ASSETS / "model.json")["joints_mujoco"]
    order = [native.index(n) for n in cfg.algo.config.actor.backbone.joint_names]
    lib = joblib.load(a.library, mmap_mode="r")
    with (CONFIG / "motions.tsv").open() as f:
        catalog = list(csv.DictReader(f, delimiter="\t"))
    reserved = {r["subject"] for r in catalog if r["split"] != "train" and r["source"].endswith(".csv")}
    rows = [
        r
        for r in catalog
        if r["split"] == "train"
        and r["subject"] not in reserved
        and r["key"] in lib
        and r["source"].endswith(".csv")
    ]
    if not rows:
        raise ValueError("No paired training subjects in the reference library")
    selected = [rows[j] for j in rng.permutation(len(rows))[: a.clips]]
    g = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [g.joint(i).name for i in range(1, g.njnt)]
    xx, yy = [], []
    for row in selected:
        item = lib[row["key"]]
        q = load_csv(a.bones / row["source"], names)[0]
        dof = item["dof"][:, order]
        if abs(len(q) - len(dof)) > 2:
            raise ValueError("Unpaired motion " + row["key"])
        xyz, quat = tracker_recording(q, g)
        n = min(len(q), len(dof))
        t = rng.choice(n, min(96, n), replace=False)
        f = np.minimum(t[:, None] + 5 * np.arange(10), len(dof) - 1)
        orient = Rotation.from_euler("z", -np.repeat(head_yaw(quat[t, 2]), 10))
        orient = orient * Rotation.from_quat(item["root_rot"][f].reshape(-1, 4), scalar_first=True)
        root = root_trajectory_features(
            torch.from_numpy(item["root_trans_offset"][f]), torch.from_numpy(item["root_rot"][f])
        ).numpy()
        xx.append(features(xyz, quat)[t])
        yy.append(
            np.concatenate(
                (
                    dof[f],
                    np.gradient(dof, 0.02, axis=0)[f],
                    orient.as_matrix()[:, :, :2].reshape(-1, 10, 6),
                    root,
                ),
                axis=2,
            )
            .reshape(-1, 630)
            .astype("f")
        )
    x, y = [torch.from_numpy(np.concatenate(parts)) for parts in (xx, yy)]
    model = ReferenceFit()
    model.x_mean.copy_(x.mean(0))
    model.x_scale.copy_(x.std(0).clamp_min(0.025))
    model.y_mean.copy_(y.mean(0))
    model.y_scale.copy_(y.std(0).clamp_min(0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00065)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.steps, eta_min=0.000065)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=a.project,
        name="PM01 three trackers to robot references",
        dir=str(a.output.parent),
        mode="disabled" if a.no_wandb else "online",
        config={"clips": len(selected), "frames": len(x), "steps": a.steps, "preview_ms": 180},
    ) as wb:
        for step in range(a.steps):
            ix = torch.randint(len(x), (256,))
            pred = model(x[ix])
            loss = torch.nn.functional.smooth_l1_loss((pred - y[ix]) / model.y_scale, torch.zeros_like(pred))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % 100 == 0:
                wb.log({"update": step, "normalized_pose_loss": float(loss.detach())})
        tmp = a.output.with_suffix(".tmp")
        torch.save(
            {
                "format": "pm01-three-point-reference-v1",
                "model": model.state_dict(),
                "order": list(cfg.algo.config.actor.backbone.joint_names),
            },
            tmp,
        )
        tmp.replace(a.output)
        write(
            a.output.with_suffix(".json"),
            dict(
                frames=len(x),
                keys=[r["key"] for r in selected],
                subjects=sorted({r["subject"] for r in selected}),
                steps=a.steps,
                lag_ms=180,
                source_sha256=digest(a.library),
                weights_sha256=digest(a.output),
                wandb=wb.url,
            ),
        )
        if not a.no_wandb:
            wb.save(str(a.output.resolve()), base_path=str(a.output.parent.resolve()), policy="now")


def load(path):
    return load_state(torch.load(path, map_location="cpu", weights_only=True))


def load_state(state):
    from omegaconf import OmegaConf

    from pm01.paths import CONFIG

    if state["format"] not in (
        "pm01-inferred-ankles-v1",
        "pm01-single-ankle-fill-v1",
        "pm01-tracker-leg-history-v1",
        "pm01-tracker-leg-feedback-v1",
        "pm01-tracker-symmetry-v1",
        "pm01-three-point-reference-v1",
        "pm01-tracker-retrieval-v1",
        "pm01-five-point-reference-v1",
        "pm01-five-point-short-preview-v1",
        "pm01-three-point-short-preview-v1",
        "pm01-long-headset-reference-v1",
        "pm01-tracker-forecast-v1",
    ):
        raise ValueError("Unsupported tracker reference estimator")
    cfg = OmegaConf.load(CONFIG / "training.yaml")
    if list(cfg.algo.config.actor.backbone.joint_names) != state["order"]:
        raise ValueError("Tracker target joint order does not match the configured SONIC actor")
    if state["format"] == "pm01-inferred-ankles-v1":
        from pm01.ankle_completion import CompletedAnkles

        return CompletedAnkles(load_state(state["parent"]), state).eval()
    if state["format"] == "pm01-single-ankle-fill-v1":
        from pm01.ankle_completion import SingleAnkleCompletion

        return SingleAnkleCompletion(load_state(state["parent"]), state).eval()
    if state["format"] == "pm01-tracker-leg-history-v1":
        from pm01.tracker_leg_history import LegHistory

        return LegHistory(load_state(state["parent"]), state).eval()
    if state["format"] == "pm01-tracker-leg-feedback-v1":
        from pm01.tracker_leg_feedback import LegFeedback

        return LegFeedback(load_state(state["parent"]), state).eval()
    if state["format"] == "pm01-tracker-symmetry-v1":
        from pm01.tracker_symmetry import SymmetricReference

        return SymmetricReference(load_state(state["parent"]), state).eval()
    if state["format"] == "pm01-tracker-forecast-v1":
        from pm01.forecast_trackers import SensorForecast, ForecastReference
        parent = ReferenceFit(490 if state["ankles"] else 310)
        parent.load_state_dict(state["model"])
        forecast = SensorForecast()
        forecast.load_state_dict(state["forecast"])
        return ForecastReference(parent, forecast).eval()
    model = ReferenceFit(
        {
            "pm01-five-point-reference-v1": 490,
            "pm01-five-point-short-preview-v1": 490,
            "pm01-long-headset-reference-v1": len(LONG_OFFSETS) * 31,
        }.get(state["format"], 310)
    )
    if state["format"] in ("pm01-five-point-short-preview-v1", "pm01-three-point-short-preview-v1"):
        preview = state["preview"]
        if not isinstance(preview, int) or not 0 <= preview < PREVIEW:
            raise ValueError("Invalid short-lookahead tracker checkpoint")
        model.offsets = HISTORY + preview
    model.load_state_dict(state["model"])
    if state["format"] == "pm01-tracker-retrieval-v1":
        from pm01.tracker_retrieval import RetrievedReference

        return RetrievedReference(model, state).eval()
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("library", "bones", "output"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--clips", type=int, default=768)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args()
    if min(args.clips, args.steps, args.threads) < 1:
        p.error("Training sizes must be positive")
    fit(args)
