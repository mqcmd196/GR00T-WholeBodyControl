"""Online action imitation with teacher labels on both teacher and student trajectories."""

import torch
from torch.nn.functional import smooth_l1_loss


def train_rollout(
    env,
    teacher,
    student,
    optimizer,
    obs,
    teacher_envs,
    *,
    teacher_probability,
    steps=24,
    minibatch_size=2048,
    pack_tokenizer=None,
):
    """Keep the controller fixed for each episode, and label every training state."""
    if not 0 <= teacher_probability <= 1 or steps < 1 or minibatch_size < 1:
        raise ValueError("Invalid rollout or mixture settings")
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Imitation requires a frozen teacher in evaluation mode")
    if teacher.max_rollout_history != 1 or student.max_rollout_history != 1:
        raise ValueError("Policy observation histories must be supplied by the environment")
    states = {key: [] for key in ("actor_obs", "tokenizer")}
    targets = []
    teacher_decisions = 0
    with torch.no_grad():
        for _ in range(steps):
            token = obs["tokenizer"] if pack_tokenizer is None else pack_tokenizer(obs["tokenizer"])
            state = {
                "actor_obs": obs["actor_obs"].detach().clone().unsqueeze(1),
                "tokenizer": token.detach().clone().unsqueeze(1),
            }
            target = teacher(state).squeeze(1)
            prediction = student(state).squeeze(1)
            if target.shape != prediction.shape or target.shape != (len(teacher_envs), 24):
                raise ValueError("Teacher and student must use the same 24 named PM01 actions")
            if not torch.isfinite(target).all() or not torch.isfinite(prediction).all():
                raise FloatingPointError("Nonfinite policy action during imitation")
            actions = torch.where(teacher_envs[:, None], target, prediction).clamp(-20, 20)
            teacher_decisions += teacher_envs.sum()
            for key, value in state.items():
                states[key].append(value)
            targets.append(target)
            raw_obs, _, terminated, truncated, _ = env.env.step(actions)
            obs = env.process_raw_obs(raw_obs, pack_tokenizer is None)
            done = terminated | truncated
            sampled = torch.rand(done.shape, device=done.device) < teacher_probability
            teacher_envs = torch.where(done, sampled, teacher_envs)

    data = {key: torch.cat(values) for key, values in states.items()}
    labels = torch.cat(targets)
    shuffled = torch.randperm(len(labels), device=labels.device)
    loss_sum = labels.new_zeros(())
    for indices in shuffled.split(minibatch_size):
        prediction = student({key: value[indices] for key, value in data.items()}).squeeze(1)
        loss = smooth_l1_loss(prediction, labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_sum += loss.detach() * indices.numel()
    metrics = {
        "imitation_loss": (loss_sum / len(labels)).item(),
        "teacher_control_fraction": (teacher_decisions / len(labels)).item(),
        "labeled_states": len(labels),
    }
    return obs, teacher_envs, metrics
