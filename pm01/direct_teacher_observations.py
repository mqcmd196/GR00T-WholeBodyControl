"""Root trajectory features without the missing upstream matrix-to-6D helper."""

import torch


def root_trajectory_features(position, quaternion_wxyz):
    """(N,F,3/4) -> (N,F,9), first-frame projected-root/heading coordinates.

    The six rotation entries are the first two matrix columns flattened in
    row-major order, matching SONIC's rot6d_to_quat_first_two_cols convention.
    """
    assert position.shape[:-1] == quaternion_wxyz.shape[:-1]
    q = quaternion_wxyz / quaternion_wxyz.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    matrix = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(q.shape[:-1] + (3, 3))
    yaw = torch.atan2(matrix[:, 0, 1, 0], matrix[:, 0, 0, 0])
    c, s = yaw.cos(), yaw.sin()
    zero = torch.zeros_like(c)
    one = torch.ones_like(c)
    inverse_heading = torch.stack([c, s, zero, -s, c, zero, zero, zero, one], -1).reshape(
        -1, 1, 3, 3
    )
    origin = position[:, :1].clone()
    origin[..., 2] = 0
    local_pos = (inverse_heading @ (position - origin).unsqueeze(-1)).squeeze(-1)
    local_rotation = inverse_heading @ matrix
    return torch.cat([local_pos, local_rotation[..., :2].flatten(-2)], -1)


def twist_heading_preview(preview):
    """Express a packed (position, first two rotation columns) preview in the initial Z-twist frame."""
    # The input already uses projected forward as its heading. The Z twist
    # of its first rotation gives the residual rotation between the frames.
    columns = preview[..., 3:].unflatten(-1, (3, 2))
    first = columns[..., 0, :, :]
    cosine = first[..., 0, 0] + first[..., 1, 1]
    sine = first[..., 1, 0] - first[..., 0, 1]
    norm = torch.hypot(cosine, sine)
    # For an upside-down root the twist is undefined. Keep the supplied heading.
    safe = norm > 1.e-6
    c = torch.where(safe, cosine / norm.clamp_min(1.e-6), 1.)[..., None, None]
    s = torch.where(safe, sine / norm.clamp_min(1.e-6), 0.)[..., None, None]
    frame = torch.cat((preview[..., :3, None], columns), dim=-1)
    x, y, z = frame.unbind(-2)
    rotated = torch.stack((c * x + s * y, c * y - s * x, z), dim=-2)
    return torch.cat((rotated[..., 0], rotated[..., 1:].flatten(-2)), dim=-1)


def root_transforms(env, command_name, non_flatten=False):
    cmd = env.command_manager.get_term(command_name)
    positions = cmd.motion_lib.get_root_pos_w(cmd.future_motion_ids, cmd.future_time_steps).view(
        cmd.num_envs, cmd.num_future_frames, 3
    )
    rotations = cmd.motion_lib.get_root_quat_w(cmd.future_motion_ids, cmd.future_time_steps).view(
        cmd.num_envs, cmd.num_future_frames, 4
    )
    features = root_trajectory_features(positions, rotations)
    return features if non_flatten else features.flatten(1)


def measured_pelvis_vertical(env):
    """World vertical link-origin height above the flat terrain and vertical velocity."""
    robot = env.scene["robot"]
    height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return torch.stack([height, robot.data.root_link_lin_vel_w[:, 2]], dim=-1)
