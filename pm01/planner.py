"""Run NVIDIA's released G1 kinematic planner and retarget its output to PM01."""

from contextlib import redirect_stdout
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from pm01.paths import digest
from pm01.sources import G1_REV

SHA = "39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea"


GAITS = {"idle": 0, "slow_walk": 1, "walk": 2, "run": 3, "squat": 4, "kneel_both": 5, "kneel": 6, "crawl": 8}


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

    def predict(self, context, speed, heading, facing, seed, *, gait=None, height=None):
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
        if gait is not None:
            if gait not in GAITS:
                raise ValueError("Unknown planner gait")
            mode = GAITS[gait]
        if height is not None and (mode not in (4, 5, 6, 8) or not np.isfinite(height) or not .2 <= height <= .8):
            raise ValueError("Choose 0.2–0.8 m height for squat, kneel or crawl")
        inputs = dict(
            context_mujoco_qpos=context[None],
            target_vel=np.array([speed], "f"),
            mode=np.array([mode], "int64"),
            movement_direction=direction(heading),
            facing_direction=direction(facing),
            height=np.array([-1.0 if height is None else height], "f"),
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


def generate(planner, context, commands, seed, *, gait=None, height=None):
    """Roll the learned 30 Hz planner forward. Commands are (seconds, speed, heading, facing)."""
    parts = []
    for seconds, speed, heading, facing in commands:
        remaining = round(seconds * 30)
        if remaining < 1:
            raise ValueError("Each command must cover at least one planner frame")
        while remaining:
            poses = planner.predict(context, speed, heading, facing, seed, gait=gait, height=height)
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

    def __init__(self, planner, cfg, seed):
        from pm01.bones_retarget import Retargeter

        self.planner = planner
        self.seed = seed
        with redirect_stdout(sys.stderr):
            self.retarget = Retargeter()
        joint_names = [self.retarget.m.joint(i).name for i in range(1, self.retarget.m.njnt)]
        self.joint_indices = [
            joint_names.index(n) for n in cfg.algo.config.actor.backbone.joint_names
        ]
        self.context = np.tile(self.retarget.g.qpos0, (4, 1))
        self.segment = None
        self.reference = None
        self.cursor = 0
        self.previous = None
        self.replans = []

    def build(self, context, desired, root_xy, seed):
        from pm01.plant import control_reference

        speed, heading = desired[:2]
        facing = desired[2] if len(desired) > 2 else heading
        segment = generate(self.planner, context, [(1.4, speed, heading, facing)], seed)
        motion, report = self.retarget.convert(segment)
        motion["root_trans_offset"][:, :2] += root_xy - motion["root_trans_offset"][0, :2]
        return segment, control_reference(motion, self.joint_indices), report["accepted"]

    def context_at(self, index):
        if self.segment is None:
            return self.context.copy()
        final = np.clip(index, 0, len(self.segment) - 1)
        return self.segment[np.maximum(0, final + np.array([-5, -3, -2, 0]))].copy()

    def install(self, tick, desired, prediction):
        self.segment, self.reference, accepted = prediction
        self.cursor = 0
        self.previous = tuple(desired)
        self.replans.append(
            dict(frame=tick, speed=desired[0], heading=desired[1], geometry_accepted=accepted)
        )

    def sample(self):
        index = min(self.cursor, len(self.reference["dof_pos"]) - 1)
        self.cursor += 1
        return self.reference, index

    def next(self, tick, desired, root_xy):
        if self.previous != tuple(desired) or (desired[0] > 0 and self.cursor >= 40):
            prediction = self.build(
                self.context_at(self.cursor - 1), desired, root_xy, self.seed + len(self.replans)
            )
            self.install(tick, desired, prediction)
        return self.sample()


class BufferedReference:
    """Run one planner/IK prediction at a time outside the wall-clock policy loop."""

    def __init__(self, path, root_xy):
        from concurrent.futures import ThreadPoolExecutor

        self.path = path
        self.path.next(0, (0.0, 0.0), root_xy)
        self.path.cursor = 0
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pm01-planner")
        self.pending = None
        self.replans = path.replans

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)

    def next(self, tick, desired, root_xy):
        desired = tuple(desired)
        path = self.path
        if self.pending is not None:
            switch, command, prediction = self.pending
            if prediction.done() and (tick >= switch or command != desired):
                result = prediction.result()
                if command == desired:
                    path.install(tick, command, result)
                    path.replans[-1]["late_frames"] = tick - switch
                self.pending = None
        change = desired != path.previous
        if self.pending is None and (change or (desired[0] > 0 and path.cursor >= 1)):
            # Build the next horizon as soon as its predecessor starts. Its four input
            # poses must come from the intended hand-off, even when IK takes a second.
            lead = 1 if path.previous[0] == 0 else max(1, 56 - path.cursor)
            context = path.context_at(path.cursor + lead - 1)
            future = self.worker.submit(
                path.build, context, desired, root_xy.copy(), path.seed + len(self.replans)
            )
            self.pending = (tick + lead, desired, future)
        return path.sample()
