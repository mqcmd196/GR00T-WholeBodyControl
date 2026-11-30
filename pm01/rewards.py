import torch

FEET = ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R")
ENDS = ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R", "LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R")


def foot_terms(command, std=0.1):
    assert std > 0
    names = list(command.cfg.body_names)
    indices = [names.index(name) for name in FEET]
    error = command.body_pos_relative_w - command.robot_body_pos_w
    squared = error.square().sum(-1)
    worst = squared[:, indices].max(-1).values
    return torch.exp(-worst / std**2), worst, squared


def position_and_deficit(
    env, command_name, std, scale, threshold, down_threshold, root_height_threshold
):
    cmd = env.command_manager.get_term(command_name)
    diff = cmd.anchor_pos_w - cmd.robot_anchor_pos_w
    position = torch.exp(-diff.square().sum(dim=-1) / (std * std))
    bound = torch.where(
        cmd.running_ref_root_height < root_height_threshold, down_threshold, threshold
    )
    cost = ((diff[:, 2] / bound - 0.2) / 0.8).clamp(0, 1).square()
    meter = getattr(cmd, "root_deficit_stats", None)
    if meter is not None and not cmd.is_evaluating:
        meter[0] += cost.numel()
        meter[1] += (cost > 0).sum()
        meter[2] += cost.sum()
    return position - scale * cost


def height_cost(error_z, running_ref_height, threshold, down_threshold, root_height_threshold):
    bound = torch.where(running_ref_height < root_height_threshold, down_threshold, threshold)
    return ((error_z.abs().amax(dim=1) / bound - 0.2) / 0.8).clamp(0, 1).square()


def foot_and_height(
    env, command_name, std, penalty_scale, threshold, down_threshold, root_height_threshold
):
    cmd = env.command_manager.get_term(command_name)
    foot, _, _ = foot_terms(cmd, std)
    names = list(cmd.cfg.body_names)
    ids = [names.index(k) for k in ENDS]
    err = cmd.body_pos_relative_w[:, ids, 2] - cmd.robot_body_pos_w[:, ids, 2]
    cost = height_cost(
        err, cmd.running_ref_root_height, threshold, down_threshold, root_height_threshold
    )
    assert cost.shape == foot.shape
    return foot - penalty_scale * cost
