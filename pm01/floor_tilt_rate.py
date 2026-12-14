"""Reward a low floor teacher for rotating the pelvis at the tilt rate of its reference."""

import torch

from gear_sonic.isaac_utils.rotations import quat_rotate_inverse
from pm01.paths import WORK, read

PREVIEW = 5
DT = 0.02
LOW = 0.45
MIN_RATE = 0.5


def body_gravity(quat):
    down = torch.zeros_like(quat[:, 1:])
    down[:, 2] = -1
    return quat_rotate_inverse(quat, down, False)


def tilt_rate(quat, world_omega):
    return torch.linalg.cross(body_gravity(quat), quat_rotate_inverse(quat, world_omega, False))


def tilt_credit(actual, desired):
    speed = desired.norm(dim=1)
    return (1 - (actual - desired).norm(dim=1) / speed.clamp_min(MIN_RATE)).clamp(0, 1)


class FloorTiltRate:
    def __init__(self, cmd):
        lib = cmd.motion_lib
        keys = list(lib.curr_motion_keys)
        motions = read(WORK / "lying-training-panel.json")["motions"]
        self.keys = [m["key"] for m in motions]
        if any(m["split"] != "train" for m in motions) or not set(self.keys) <= set(keys):
            raise ValueError("All measured floor motions must be in the training library")
        index = {name: i for i, name in enumerate(self.keys)}
        self.lookup = cmd.motion_ids.new_tensor([index.get(k, -1) for k in keys])
        self.base = cmd.robot.body_names.index("LINK_BASE")
        if cmd.robot_anchor_body_index != self.base or cmd.motion_anchor_body_index != 0:
            raise ValueError("The floor tilt rate requires the pelvis as the reference and physical anchor")
        # Actual concatenated library boundaries prevent previews from entering the next clip.
        ends = torch.cat((lib.length_starts[1:], lib.length_starts.new_tensor([len(lib.body_quat_w)])))
        self.length = ends - lib.length_starts
        if len(keys) != len(self.length) or self.length.min().item() < 1:
            raise ValueError("Invalid motion library boundaries")
        self.frames = 0
        self.counts = torch.zeros(len(self.keys), 3, device=self.lookup.device, dtype=torch.long)
        self.sums = torch.zeros(4, device=self.lookup.device, dtype=torch.float64)
        self.checks = []
        self.check_next = True

    def measure(self, cmd):
        lib = cmd.motion_lib
        motion = cmd.motion_ids.long()
        phase = (cmd.motion_start_time_steps + cmd.time_steps).long()
        last = self.length[motion] - 1
        start = torch.minimum(phase.clamp_min(0), last)
        end = torch.minimum(start + PREVIEW, last)
        before = body_gravity(lib.get_root_quat_w(motion, start))
        after = body_gravity(lib.get_root_quat_w(motion, end))
        desired = (after - before) / (DT * PREVIEW)
        speed = desired.norm(dim=1)
        row = self.lookup[motion]
        enabled = (
            (row >= 0)
            & (phase >= 0)
            & (phase + PREVIEW <= last)
            & (lib.get_root_pos_w(motion, start)[:, 2] < LOW)
            & (speed >= MIN_RATE)
        )
        robot = cmd.robot
        actual = tilt_rate(robot.data.body_quat_w[:, self.base], robot.data.body_ang_vel_w[:, self.base])
        projected = (actual * desired).sum(dim=1) / speed.clamp_min(MIN_RATE)
        reward = torch.where(enabled, tilt_credit(actual, desired), 0.0)
        slow = enabled & (projected < 0.5 * speed)
        credited = enabled & (reward > 0)
        self.frames += len(motion)
        self.counts.index_add_(0, row.clamp_min(0), torch.stack((enabled, slow, credited), dim=1).long())
        self.sums += torch.stack(
            (
                (speed * enabled).sum(),
                (projected * enabled).sum(),
                (actual.norm(dim=1) * enabled).sum(),
                reward.sum(),
            )
        ).double()
        if self.check_next and enabled.any():
            view = robot.root_physx_view
            rotation = view.get_link_transforms()[enabled, self.base, 3:][:, [3, 0, 1, 2]]
            omega = view.get_link_velocities()[enabled, self.base, 3:]
            # Change frames after taking the cross product in world coordinates.
            direction = torch.zeros_like(omega)
            direction[:, 2] = -1
            raw = quat_rotate_inverse(rotation, torch.linalg.cross(direction, omega), False)
            error = (raw - actual[enabled]).abs().max().item()
            if not error <= 1e-4:
                raise RuntimeError(f"Floor tilt-rate PhysX readback differs by {error}")
            self.checks.append(dict(frames=int(enabled.sum().item()), max_rate_error_s=error))
            self.check_next = False
        return reward

    def receipt(self):
        return dict(
            frames=self.frames,
            keys=self.keys,
            counts=self.counts.tolist(),
            sums=self.sums.tolist(),
            readbacks=self.checks,
        )


def tracking_floor_tilt_rate(env, command_name):
    cmd = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "pm01_floor_tilt"):
        if abs(env.step_dt - DT) > 1e-7:
            raise ValueError("Five preview frames must span 100 ms")
        cmd.pm01_floor_tilt = FloorTiltRate(cmd)
    return cmd.pm01_floor_tilt.measure(cmd)
