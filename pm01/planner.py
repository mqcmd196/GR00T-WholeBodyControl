"""Run NVIDIA's released G1 kinematic planner and retarget its output to PM01."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from pm01.paths import digest
from pm01.sources import G1_REV

SHA = "39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea"


class Planner:
    def __init__(self, path=None):
        import onnxruntime as ort

        if not path:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download("nvidia/GEAR-SONIC", "planner_sonic.onnx", revision=G1_REV)
        if digest(path) != SHA:
            raise ValueError("Unexpected G1 planner revision")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])

    def predict(self, context, speed, heading, facing, seed):
        context = np.asarray(context, dtype="f")
        if (
            context.shape != (4, 36)
            or not np.isfinite(context).all()
            or not np.isfinite([speed, heading, facing]).all()
            or speed < 0
        ):
            raise ValueError("Expected four valid G1 poses and nonnegative speed")

        def direction(angle):
            return np.array([[np.cos(angle), np.sin(angle), 0]], dtype="f")

        mode = 0 if speed == 0 else 2 if speed < 1.8 else 3
        inputs = dict(
            context_mujoco_qpos=context[None],
            target_vel=np.array([speed], "f"),
            mode=np.array([mode], "int64"),
            movement_direction=direction(heading),
            facing_direction=direction(facing),
            height=np.array([-1.0], "f"),
            random_seed=np.array([seed], "int64"),
            has_specific_target=np.zeros((1, 1), "int64"),
            specific_target_positions=np.zeros((1, 4, 3), "f"),
            specific_target_headings=np.zeros((1, 4), "f"),
            allowed_pred_num_tokens=np.ones((1, 11), "int64"),
        )
        poses, count = self.session.run(["mujoco_qpos", "num_pred_frames"], inputs)
        n = int(np.asarray(count).item())
        if not 4 < n <= poses.shape[1] or not np.isfinite(poses[0, :n]).all():
            raise ValueError("Invalid planner prediction")
        return poses[0, :n].copy()


def generate(planner, context, commands, seed):
    """Roll the learned 30 Hz planner forward. Commands are (seconds, speed, heading, facing)."""
    parts = []
    for seconds, speed, heading, facing in commands:
        remaining = round(seconds * 30)
        if remaining < 1:
            raise ValueError("Each command must cover at least one planner frame")
        while remaining:
            poses = planner.predict(context, speed, heading, facing, seed)
            seed += 1
            # Upstream includes the four supplied context frames at the head of its prediction.
            take = min(remaining, len(poses) - 4, 15)
            part = poses[4 : 4 + take]
            parts.append(part)
            context = np.concatenate((context, part))[-4:]
            remaining -= take
    raw = np.concatenate(parts)
    t = np.arange(len(raw)) / 30
    u = np.arange(1 + int(np.floor(t[-1] * 50))) / 50
    out = np.stack([np.interp(u, t, x) for x in raw.T], axis=1)
    out[:, 3:7] = Slerp(t, Rotation.from_quat(raw[:, 3:7], scalar_first=True))(u).as_quat(
        scalar_first=True
    )
    return out


class PlannedReference:
    """Keep the 30 Hz G1 context and the current 50 Hz PM01 horizon in the same world frame."""

    def __init__(self, planner, cfg, folder, seed):
        from pm01.bones_retarget import Retargeter

        self.planner = planner
        self.cfg = cfg
        self.folder = folder
        self.seed = seed
        self.retarget = Retargeter()
        self.context = np.tile(self.retarget.g.qpos0, (4, 1))
        self.segment = None
        self.reference = None
        self.cursor = 0
        self.previous = None
        self.replans = []

    def next(self, tick, desired, root_xy):
        from pm01.evaluate import build_references

        speed, heading = desired
        if self.previous != tuple(desired) or (speed > 0 and self.cursor >= 40):
            if self.segment is not None:
                latest = min(max(0, self.cursor - 1), len(self.segment) - 1)
                self.context = self.segment[
                    np.maximum(0, latest + np.array([-5, -3, -2, 0]))
                ].copy()
            self.segment = generate(
                self.planner,
                self.context,
                [(1.4, speed, heading, heading)],
                self.seed + len(self.replans),
            )
            motion, report = self.retarget.convert(self.segment)
            motion["root_trans_offset"][:, :2] += root_xy - motion["root_trans_offset"][0, :2]
            self.reference = build_references(self.cfg, self.folder, {"plan": motion})["plan"]
            self.cursor = 0
            self.previous = tuple(desired)
            self.replans.append(
                dict(frame=tick, speed=speed, heading=heading, geometry_accepted=report["accepted"])
            )
        index = min(self.cursor, len(self.reference["dof_pos"]) - 1)
        self.cursor += 1
        return self.reference, index
