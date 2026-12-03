"""Compute the SONIC lookahead from commands received so far, using the serial PM01 skeleton."""

import time
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from pm01.direct_teacher_observations import root_trajectory_features
from pm01.run_command_series import motion


class RollingRun:
    def __init__(self, source, audit, cfg, initial, entry, bias, block=8):
        self.source = source
        self.audit = audit
        self.ref = initial
        self.entry = entry
        self.bias = bias
        self.block = block
        self.end = entry
        self.times = []
        m = audit.model
        actor = cfg.algo.config.actor.backbone
        self.joints = [m.joint(name).id - 1 for name in actor.joint_names]
        self.bodies = [m.body(name).id for name in cfg.manager_env.commands.motion.body_names]
        self.root = m.body("LINK_BASE").id
        self.samples = 0

    def update(self, t, commands, changed=False):
        if t < self.end and not changed:
            return self.ref
        started = time.perf_counter()
        first = t - self.entry
        count = min(self.block, len(self.ref["future"]) - t - 46)
        if first < 0 or count <= 0:
            return self.ref
        # Include an extra frame to get the last forward difference.
        item = motion(
            self.source,
            commands,
            first + count + 46,
            self.audit,
            bank_turn=True,
            slow_bias=self.bias,
            start_frame=first,
        )
        quality = self.audit.check(item)
        if not quality["accepted"]:
            raise ValueError(f"Rolling reference rejected at tick {first}: {quality['rejection_reasons']}")
        q = item["dof"]
        interval = slice(t, t + len(q) - 1)
        self.ref["dof_pos"][interval] = q[:-1, self.joints]
        self.ref["dof_vel"][interval] = np.diff(q[:, self.joints], axis=0) * 50
        rot = Rotation.from_quat(item["root_rot"][:-1], scalar_first=True)
        self.ref["root_quat_w"][interval] = rot.as_quat(scalar_first=True)
        self.ref["root_pos_w"][interval] = item["root_trans_offset"][:-1]
        m, d = self.audit.model, self.audit.data
        # Only the current body targets are needed for the SDK termination checks.
        for j in range(count):
            d.qpos[:] = np.r_[item["root_trans_offset"][j], item["root_rot"][j], q[j]]
            mujoco.mj_kinematics(m, d)
            self.ref["body_pos_w"][t + j] = d.xpos[self.bodies]
        ii = np.arange(count)[:, None] + np.arange(10) * 5 + t
        self.ref["root_features"][t : t + count] = (
            root_trajectory_features(
                torch.from_numpy(self.ref["root_pos_w"][ii]), torch.from_numpy(self.ref["root_quat_w"][ii])
            )
            .flatten(1)
            .numpy()
        )
        self.end = t + count
        self.samples += count
        self.times.append(time.perf_counter() - started)
        return self.ref
