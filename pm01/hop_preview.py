"""Choose a 40 ms standing jump using two forward simulations before releasing the command."""

import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from pm01.evaluate import simulate
from pm01.hop_action_policy import ActionCorrection
from pm01.hop_replay import HopStart
from pm01.hop_teacher import evaluate_jump


class MeasuredJumpStart(HopStart):
    """Reconstruct standing height on a flat floor using encoder angles and IMU tilt."""

    def observe(self, joints, quaternion):
        q = np.asarray(joints)
        if q.shape != (24,) or not np.isfinite(q).all():
            raise ValueError("Expected 24 measured joint angles for the standing jump")
        roll_pitch = Rotation.from_quat(quaternion, scalar_first=True).as_euler("xyz")[:2]
        self.joints = np.round(q / 0.002) * 0.002
        self.tilt = np.round(roll_pitch / 0.002) * 0.002

    def init(self, ref):
        self.heights, self.contacts, self.posture = [], [], []
        data = mujoco.MjData(self.m)
        data.qpos[:3] = [0, 0, 0.8]
        data.qpos[self.q] = self.joints
        data.qpos[3:7] = Rotation.from_euler("xyz", [*self.tilt, 0]).as_quat(scalar_first=True)
        data.qvel[:] = 0
        mujoco.mj_forward(self.m, data)
        data.qpos[2] -= min(mujoco.mj_geomDistance(self.m, data, self.floor, int(g), 2, None) for g in self.soles)
        mujoco.mj_forward(self.m, data)
        return data


class PreviewJump:
    def __init__(self, model, cfg, actor, parent, alternate):
        self.model = model
        self.cfg = cfg
        self.commands = [ActionCorrection(w, actor) for w in (parent, alternate)]
        self.selected = 0
        self.report = None

    def at(self, obs, ref, t, data, sdk):
        if t == 0:
            self.model.observe(data.qpos[sdk.q], data.xquat[sdk.base])
            start = time.monotonic()
            predictions = []
            for controller in self.commands:
                result = simulate(self.model, self.cfg, controller, ref, 2)
                physical = evaluate_jump(
                    self.model.heights,
                    self.model.contacts,
                    self.model.posture,
                    self.model.feet,
                    expected_frames=len(ref["future"]),
                )
                predictions.append(bool(physical["success"] and result["completed"]))
            self.selected = int(predictions == [False, True])
            self.report = dict(
                predicted_success=predictions, selected=self.selected, planning_wall_s=time.monotonic() - start
            )
        return self.commands[self.selected].at(obs, ref, t, data, sdk)
