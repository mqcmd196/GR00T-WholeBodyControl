"""Join the SDK running launch to a stream of walking commands on one SONIC actor."""

from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from pm01.directional_commands import WalkingReference
from pm01.evaluate import OfficialStand, SDKReferences, prepare_handover, stand_pose
from pm01.native_run_command import load_reference
from pm01.paths import SDK
from pm01.run_course import calibrated
from pm01.run_stride import extend


class WalkRunReference(WalkingReference):
    def __init__(self, sdk, cfg, walking_bank, duration, policy, running_reference, calibration):
        super().__init__(sdk, cfg, walking_bank, duration)
        source, _, _ = load_reference(running_reference, SDK, 9)
        # Leave room for extend() to construct at least one repeated, blended stride.
        source = {k: v[:1000] if isinstance(v, np.ndarray) else v for k, v in source.items()}
        repeated, stride = extend(source, 22)
        aligned = calibrated(repeated, calibration, policy, running_reference)
        with tempfile.TemporaryDirectory() as tmp:
            ref = SDKReferences(cfg).build(Path(tmp), {"run": aligned})["run"]
        neutral = OfficialStand(cfg, stand_pose(sdk.names))
        joined, _ = prepare_handover(neutral, ref, cfg.manager_env.commands.motion.body_names)
        transfer = len(joined["dof_pos"]) - len(ref["dof_pos"])
        start = transfer + stride["end_frame"]
        end = start + stride["end_frame"] - stride["start_frame"]
        poses = np.column_stack([joined[k] for k in ("root_pos_w", "root_quat_w", "dof_pos")]).astype(float)
        self.launch = poses[:start].copy()
        self.seam = poses[start, :2].copy()
        self.poses["run"] = poses[start:end].copy()
        self.poses["run"][:, :2] -= self.seam
        self.displacements["run"] = poses[end, :2] - self.seam
        if not self.geometry.project(self.launch) or not self.geometry.project(self.poses["run"]):
            raise ValueError("Self-contact in the SDK running launch or repeated stride")

    def _switch(self, tick, name, facing):
        if name != "run":
            return super()._switch(tick, name, facing)
        if not np.isfinite(facing):
            raise ValueError("Expected a finite running heading")
        if (self.name, self.facing) == (name, facing):
            return True

        # Complete the preceding support and heading transfer before starting from rest.
        if not super()._switch(tick, "stand", facing):
            return False
        pivot = tick
        if self.bridge is not None:
            pivot = max(tick, self.switched + len(self.bridge) + 12)
        support = self.sample(np.arange(tick, pivot))
        anchor = self.sample(np.array([pivot]))[0, :2]
        turn = Rotation.from_euler("z", facing, degrees=True)
        planar = turn.as_matrix()[:2, :2].T
        offset = anchor - self.launch[0, :2] @ planar
        entry = self.launch.copy()
        entry[:, :2] = entry[:, :2] @ planar + offset
        entry[:, 3:7] = (turn * Rotation.from_quat(entry[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)
        self.bridge = np.concatenate((support, entry))
        self.name, self.facing = name, facing
        self.switched = tick
        self.phase = -len(self.bridge)
        self.origin = self.seam @ planar + offset
        return True
