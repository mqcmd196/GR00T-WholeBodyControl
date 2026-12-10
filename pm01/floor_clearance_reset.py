"""Restore the measured nominal floor clearance after a stationary training pose is perturbed."""

import numpy as np
import torch

from pm01.multimotion_audit import MotionAudit
from pm01.paths import WORK, read


class FloorClearanceReset:
    def __init__(self, command, work=WORK):
        self.command = command
        self.audit = MotionAudit(work / "assets")
        model = self.audit.model
        names = [model.joint(j).name for j in range(1, model.njnt)]
        robot_names = list(command.robot.joint_names)
        if len(names) != len(robot_names) or set(names) != set(robot_names):
            raise ValueError("Training and collision models must contain the same named PM01 joints")
        self.order = [robot_names.index(j) for j in names]
        library = list(command.motion_lib.curr_motion_keys)
        self.targets = {}
        for key, phases in read(work / "stationary-clearances.json")["targets"].items():
            motion = library.index(key)
            for phase, clearance in phases.items():
                if not np.isfinite(clearance) or not -.001 <= clearance <= .015:
                    raise ValueError("Invalid stationary floor reference clearance")
                self.targets[motion, int(phase)] = float(clearance)
        self.by_motion = np.zeros(len(library), dtype=np.int64)
        self.keys = library
        self.raw_penetrations = self.raw_airborne = 0
        self.max_shift = self.shift_sum = 0.
        self.check_next = True
        self.pending = None
        self.checks = []

    def adjust(self, ids, root_pos, root_quat, joints):
        if not len(ids):
            return
        cmd = self.command
        ids = torch.as_tensor(ids, device=root_pos.device)
        motion = cmd.motion_ids[ids]
        phase = (cmd.motion_start_time_steps[ids] + cmd.time_steps[ids]).long()
        origin = cmd._env.scene.env_origins[ids]
        poses = torch.cat((root_pos[ids] - origin, root_quat[ids], joints[ids][:, self.order]), dim=1)
        pairs = torch.stack((motion, phase),dim=1).cpu().tolist()
        keep = [i for i, (m, t) in enumerate(pairs) if (m,t) in self.targets]
        if not keep:
            return
        desired = np.array([self.targets[tuple(pairs[i])] for i in keep])
        selected = ids[keep]
        current = self.audit.floor_heights(poses[keep].detach().cpu().double().numpy()).min(axis=1)
        delta = desired - current
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite stationary reset collision height")
        root_pos[selected, 2] += root_pos.new_tensor(delta)
        np.add.at(self.by_motion, [pairs[i][0] for i in keep], 1)
        self.raw_penetrations += int((current < -.005).sum())
        self.raw_airborne += int((current > .015).sum())
        self.shift_sum += float(np.abs(delta).sum())
        self.max_shift = max(self.max_shift, float(np.abs(delta).max()))
        if self.check_next:
            self.pending = selected, desired

    def verify_write(self):
        if self.pending is None:
            return
        ids, desired = self.pending
        cmd = self.command
        view = cmd.robot.root_physx_view
        # PhysX returns the root link rotation in xyzw order.
        root = view.get_root_transforms()[ids]
        joints = view.get_dof_positions()[ids][:, self.order]
        poses = torch.cat((root[:, :3] - cmd._env.scene.env_origins[ids], root[:, [6,3,4,5]], joints),dim=1)
        actual = self.audit.floor_heights(poses.detach().cpu().double().numpy()).min(1)
        error = float(np.max(np.abs(actual - desired)))
        if not np.isfinite(error) or error > 1.e-4:
            raise RuntimeError(f"Stationary clearance from PhysX joint and root readback differs by {error} m")
        self.checks.append(dict(count=len(ids), max_error_m=error, min_m=float(actual.min()),max_m=float(actual.max())))
        self.pending = None
        self.check_next = False

    def receipt(self):
        return dict(keys=self.keys, counts=self.by_motion.tolist(), aligned=int(self.by_motion.sum()),
                    raw_below_minus_5mm=self.raw_penetrations, raw_above_15mm=self.raw_airborne,
                    max_absolute_shift_m=self.max_shift, sum_absolute_shift_m=self.shift_sum, readbacks=self.checks)
