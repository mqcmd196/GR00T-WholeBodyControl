"""Account for a scheduled upper-body support in the stationary teacher's contact cost."""

import numpy as np
import torch

from pm01.paths import WORK


def floor_distance(local_points, world_position, world_quaternion, origin_z):
    w, x, y, z = world_quaternion.unbind(-1)
    vertical = torch.stack((2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)), -1)
    return world_position[..., 2] - origin_z[:, None] + (local_points * vertical).sum(-1)


def support_masks(scheduled, reference_z, actual_z, upward_force, body_weight, collision):
    expected = scheduled & (reference_z.abs() <= .015)
    near = expected & (actual_z.abs() <= .015)
    credited = near & collision & (upward_force >= .10 * body_weight[:, None])
    return expected, near, credited


class FloorSupportCost:
    def __init__(self, cmd, sensor, sensor_cfg, gravity_z):
        with np.load(WORK / "floor-support.npz", allow_pickle=False) as data:
            self.names = data["bodies"].tolist()
            keys = data["keys"].tolist()
            device = cmd.motion_ids.device
            self.points = torch.as_tensor(data["points"], device=device)
            self.active = torch.as_tensor(data["active"], device=device)
        library = list(cmd.motion_lib.curr_motion_keys)
        if not set(keys).issubset(library) or len(keys) != len(set(keys)):
            raise ValueError("Unknown or duplicated floor training motion")
        self.lookup = cmd.motion_ids.new_tensor([keys.index(k) if k in keys else -1 for k in library])
        self.links = [list(cmd.cfg.body_names).index(k) for k in self.names]
        sensor_ids = [sensor.body_names.index(k) for k in self.names]
        selected = list(range(len(sensor.body_names)))[sensor_cfg.body_ids] if isinstance(
            sensor_cfg.body_ids, slice) else list(sensor_cfg.body_ids)
        self.columns = [selected.index(i) for i in sensor_ids]
        self.sensor_ids = sensor_ids
        self.weight = cmd.robot.root_physx_view.get_masses().sum(-1).to(device) * abs(gravity_z)
        if self.weight.shape != cmd.motion_ids.shape or not torch.isfinite(self.weight).all() or (self.weight <= 0).any():
            raise ValueError("Missing per-environment robot weights")
        self.counts = torch.zeros((3, len(self.names)), dtype=torch.long, device=device)

    def measure(self, env, cmd, sensor, collisions):
        motion = self.lookup[cmd.motion_ids.long()]
        time = (cmd.motion_start_time_steps + cmd.time_steps).long()
        frame = time.clamp(0, self.active.shape[1] - 1)
        key = motion.clamp_min(0)
        scheduled = self.active[key, frame] & ((motion >= 0) & (frame == time))[:, None]
        points = self.points[key, frame]
        origin = env.scene.env_origins[:, 2]
        ref = floor_distance(points, cmd.body_pos_w[:, self.links], cmd.body_quat_w[:, self.links], origin)
        actual = floor_distance(points, cmd.robot_body_pos_w[:, self.links], cmd.robot_body_quat_w[:, self.links], origin)
        masks = support_masks(scheduled, ref, actual, sensor.data.net_forces_w[:, self.sensor_ids, 2],
                              self.weight, collisions[:, self.columns])
        self.counts += torch.stack([mask.sum(0) for mask in masks])
        return masks[-1].sum(1)


def reference_support_contacts(env, threshold, sensor_cfg):
    cmd = env.command_manager.get_term("motion")
    sensor = env.scene.sensors[sensor_cfg.name]
    # Preserve Isaac Lab's original force-history threshold on every selected body.
    history = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    collision = history.norm(dim=-1).amax(dim=1) > threshold
    if not hasattr(cmd, "pm01_floor_support"):
        cmd.pm01_floor_support = FloorSupportCost(cmd, sensor, sensor_cfg, env.sim.cfg.gravity[2])
    return collision.sum(1) - cmd.pm01_floor_support.measure(env, cmd, sensor, collision)
