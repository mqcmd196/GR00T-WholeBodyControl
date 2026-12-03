"""Reference-conditioned sole clearance and floor-to-standing rewards for PM01."""

import torch

from pm01.paths import WORK, read
from pm01.rewards import FEET, foot_and_height


def lower_sole(position, quaternion, corners):
    """Lowest sole point measured by the SDK, using ankle-link transforms in wxyz order."""
    w, x, y, z = quaternion.unbind(-1)
    row = torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)
    return ((row[:, :, None, :] * corners).sum(-1).amin(-1) + position[:, :, 2]).amin(-1)


def contact_tracking(env, command_name, std, penalty_scale, threshold, down_threshold, root_height_threshold):
    existing = foot_and_height(
        env, command_name, std, penalty_scale, threshold, down_threshold, root_height_threshold
    )
    cmd = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "pm01_contact_parameters"):
        plan = read(WORK / "contact.json")
        kinds = cmd.motion_ids.new_tensor([plan["family"].get(k, 0) for k in cmd.motion_lib.curr_motion_keys])
        feet = [list(cmd.cfg.body_names).index(k) for k in FEET]
        cmd.pm01_contact_parameters = (
            kinds,
            feet,
            existing.new_tensor(plan["sole_corners"]),
            plan.get("pre_takeoff", False),
        )
    kinds, feet, corners, pre_takeoff = cmd.pm01_contact_parameters
    family = kinds[cmd.motion_ids]
    origin = env.scene.env_origins[:, 2]
    ref = lower_sole(cmd.body_pos_w[:, feet], cmd.body_quat_w[:, feet], corners) - origin
    actual = lower_sole(cmd.robot_body_pos_w[:, feet], cmd.robot_body_quat_w[:, feet], corners) - origin
    # Reward separation on flight frames and recovery of support at the measured landing.
    flight = ref > 0.01
    clearance = torch.exp(-((actual - ref) / 0.035).square())
    stance = torch.exp(-(actual.clamp_min(0) / 0.035).square())
    hopping = torch.where(flight, 2.5 * clearance, 0.45 * stance)
    root_error = cmd.robot_anchor_pos_w[:, 2] - cmd.anchor_pos_w[:, 2]
    dh = (
        cmd.robot_body_lin_vel_w[:, cmd.cfg.body_names.index("LINK_BASE"), 2]
        - cmd.body_lin_vel_w[:, cmd.cfg.body_names.index("LINK_BASE"), 2]
    )
    posture = torch.exp(-(root_error / 0.09).square())
    rise = posture * (0.6 + 0.4 * torch.exp(-(dh / 0.45).square()))
    if pre_takeoff:
        base = cmd.cfg.body_names.index("LINK_BASE")
        ref_vz = cmd.body_lin_vel_w[:, base, 2]
        actual_vz = cmd.robot_body_lin_vel_w[:, base, 2]
        # Build vertical momentum while in contact, before the clearance reward can fire.
        launch = (ref_vz > 0.20) & (ref < 0.08)
        momentum = torch.exp(-(actual_vz - ref_vz).abs() / 0.55)
        hopping += torch.where(launch, 3.0 * momentum, 0.0)
        # Match the direction of gravity in the base (heading free), including when lying on the floor.
        expected = cmd.body_quat_w[:, base]
        measured = cmd.robot_body_quat_w[:, base]

        def up_in_body(q):
            w, x, y, z = q.unbind(-1)
            return torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)

        tilt = (up_in_body(expected) - up_in_body(measured)).norm(dim=-1)
        rise += torch.exp(-tilt / 0.45) + 0.55 * momentum
    return existing + torch.where(family == 1, hopping, torch.where(family == 2, 1.8 * rise, 0.0))
