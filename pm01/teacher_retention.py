"""Compare teacher PPO restarts with optional walk masking and delay balancing."""

import copy
import os
from pathlib import Path

import torch

from pm01.learning import StageCallback, Trainer
from pm01.paths import DATA, digest, read, write

ANCHOR_UPDATES = {"anchor18": 18000, "anchor20": 20000}


def motion_groups(manifest, names, device):
    rows = [row for row in manifest["clips"] if row["split"] == "train"]
    groups = {
        row["key"]: 2 if row["source"].endswith(".csv") else (0 if row["key"].startswith("walk") else 1)
        for row in rows
    }
    if len(groups) != len(rows) or len(groups) != len(names) or groups.keys() != set(names):
        raise ValueError("Retention requires the exact training motion library")
    return torch.tensor([groups[key] for key in names], device=device)


class RetentionTrainer(Trainer):
    def _load_anchor(self, inputs):
        path = self.out / "anchor.pt"
        if not path.is_file() or path.is_symlink():
            raise ValueError("Expected a local anchor.pt checkpoint")
        anchor_sha = digest(path)
        if anchor_sha != inputs.get("anchor") or (anchor_sha == self.parent_sha) != (self.arm == "anchor20"):
            raise ValueError("Anchor checkpoint does not match the declared SHA or restart relationship")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        updates = ANCHOR_UPDATES[self.arm]
        if inputs.get("anchor_updates") != updates or checkpoint.get("updates") != updates:
            raise ValueError(f"Expected a {updates}-update retention anchor")
        self.anchor_metadata = dict(anchor=anchor_sha, anchor_updates=updates)
        return checkpoint

    def create_optimizer(self):
        if self.optimizer is None:
            self.out = Path(os.environ["PM01_STAGE_DIR"])
            inputs = read(self.out / "continuation.json")["inputs"]
            self.retention_weight = inputs["retention_weight"]
            self.arm = inputs.get("arm", "retain" if self.retention_weight else "control")
            if (
                os.environ["PM01_STAGE"] != "teacher"
                or self.arm not in ("control", "retain", "delay", "walk", "walk_delay", *ANCHOR_UPDATES)
                or self.retention_weight != (0.0 if self.arm == "control" else 0.1)
            ):
                raise ValueError("Expected a teacher trial with the declared arm's retention weight")
            self.balance_delay = self.arm in ("delay", "walk_delay", *ANCHOR_UPDATES)
            self.walk_only = self.arm in ("walk", "walk_delay")
            initial = self.out / "initial.pt"
            self.parent_sha = digest(initial)
            if (
                self.parent_sha != inputs["parent"]
                or self.parent_sha != digest(self.out / "last.pt")
                or any(self.out.glob("retention-*.json"))
            ):
                raise ValueError("Retention must start fresh from the declared parent")
            checkpoint = torch.load(initial, map_location="cpu", weights_only=True, mmap=True)
            self.parent_updates = checkpoint["updates"]
            expected_parent = 20000 if self.arm in ANCHOR_UPDATES else 18000
            if self.parent_updates != expected_parent or inputs["parent_updates"] != self.parent_updates:
                raise ValueError(f"Expected the {expected_parent}-update teacher restart")
            self.anchor_metadata = {}
            if self.arm in ANCHOR_UPDATES:
                checkpoint = self._load_anchor(inputs)
            self.parent = copy.deepcopy(self.model.policy).eval().requires_grad_(False)
            self.parent.load_state_dict(checkpoint["policy"], strict=True)
            self.groups = None
            self.counts = {}
        return super().create_optimizer()

    def _rollout_step(self, model, obs_dict):
        if self.groups is None:
            (stage,) = (cb for cb in self.callback_handler.callbacks if isinstance(cb, StageCallback))
            if stage.offset != self.parent_updates:
                raise ValueError("The PPO restart does not match the declared parent")
            self.delay = stage.delay
            command = self.env.motion_command
            self.groups = motion_groups(
                read(DATA / "manifest.json"), command.motion_lib.curr_motion_keys, command.motion_ids.device
            )
            self.parent.to(self.groups.device)
        self.frame_groups = []
        self.frame_delays = []
        return super()._rollout_step(model, obs_dict)

    def policy_step(self, policy_model, obs_dict, cur_dones=None):
        self.frame_groups.append(self.groups[self.env.motion_command.motion_ids])
        self.frame_delays.append(self.delay.ticks[:, 0].clone())
        return super().policy_step(policy_model, obs_dict, cur_dones)

    @torch.no_grad()
    def _get_rollout_data(self, obs_keys):
        data = super()._get_rollout_data(obs_keys)
        groups = torch.stack(self.frame_groups, dim=1)
        delays = torch.stack(self.frame_delays, dim=1)
        if groups.shape != data["padding_mask"].shape or delays.shape != groups.shape:
            raise ValueError("Motion and delay labels must align with the PPO rollout")
        self.frames = {
            key: (groups == index).sum()
            for index, key in enumerate(("walk_frames", "other_frames", "bones_frames"))
        }
        self.frames.update({f"frames_{20 * ticks}ms": (delays == ticks).sum() for ticks in range(3)})
        data["lafan"] = groups != 2
        data["strata"] = (3 * groups + delays).unsqueeze(-1) == torch.arange(6, device=groups.device)
        obs = data["all_obs_dict"]
        labels = []
        for start in range(0, len(groups), 128):
            chunk = {key: obs[key][start : start + 128] for key in ("tokenizer", "actor_obs")}
            labels.append(self.parent(chunk))
        data["parent_actions"] = torch.cat(labels)
        self.loss_sum = torch.zeros((), device=groups.device)
        self.frame_loss_sum = torch.zeros_like(self.loss_sum)
        self.valid_frames = groups.new_zeros(())
        self.stratum_frames = groups.new_zeros((2, 3))
        self.stratum_errors = self.loss_sum.new_zeros((2, 3))
        self.stratum_weights = torch.zeros_like(self.stratum_errors)
        self.batches = 0
        return data

    def _get_mb_rollout_data(self, rollout_data, micro_batch_inds):
        batch = super()._get_mb_rollout_data(rollout_data, micro_batch_inds)
        for key in ("parent_actions", "lafan", "strata"):
            batch[key] = rollout_data[key][micro_batch_inds]
        return batch

    def _compute_loss(self, forward_results, mb_rollout_data):
        result = super()._compute_loss(forward_results, mb_rollout_data)
        policy = forward_results["policy_results"]
        mean = policy["action_mean"]
        target = mb_rollout_data["parent_actions"]
        mask = mb_rollout_data["lafan"] & ~mb_rollout_data["mb_padding_mask"]
        if target.shape != mean.shape or mean.shape[:-1] != mask.shape:
            raise ValueError("Retention targets and action means must align frame by frame")
        error = (mean - target) / policy["action_std"].detach()
        frame_errors = error.square().mean(dim=-1).masked_fill(~mask, 0)
        total = frame_errors.sum()
        valid = mask.sum()
        strata = mb_rollout_data["strata"] & mask.unsqueeze(-1)
        counts = strata.sum(dim=(0, 1)).view(2, 3)
        sums = torch.where(strata, frame_errors.unsqueeze(-1), 0).sum(dim=(0, 1)).view(2, 3)
        denominator = valid.clamp_min(1)
        if self.balance_delay:
            delay_counts = counts.sum(dim=0)
            denominator = delay_counts.clamp_min(1) * delay_counts.count_nonzero().clamp_min(1)
        active = 1 if self.walk_only else 2
        if self.balance_delay or self.walk_only:
            loss = (sums[:active] / denominator).sum()
        else:
            loss = total / denominator
        if self.retention_weight:
            result["loss"] = result["loss"] + self.retention_weight * loss
            self.stratum_weights[:active] += counts[:active] / denominator
        self.stratum_frames += counts
        self.stratum_errors += sums.detach()
        self.loss_sum += loss.detach()
        self.frame_loss_sum += total.detach()
        self.valid_frames += valid
        self.batches += 1
        return result

    def append_to_log_dict(self, log_dict):
        super().append_to_log_dict(log_dict)
        stats = dict(
            **self.frames,
            valid_frames=self.valid_frames,
            loss_sum=self.loss_sum,
            frame_loss_sum=self.frame_loss_sum,
        )
        for index, group in enumerate(("walk", "other")):
            for ticks in range(3):
                prefix = f"{group}_{ticks * 20}ms"
                stats[f"{prefix}_frames"] = self.stratum_frames[index, ticks]
                stats[f"{prefix}_error_sum"] = self.stratum_errors[index, ticks]
                stats[f"{prefix}_weight_sum"] = self.stratum_weights[index, ticks]
        values = torch.stack(list(stats.values())).tolist()
        current = {
            key: int(value) if key in self.frames or key.endswith("_frames") else value
            for key, value in zip(stats, values, strict=True)
        }
        current["batches"] = self.batches
        for key, value in current.items():
            self.counts[key] = self.counts.get(key, 0) + value
        log_dict.update({f"retention/{key}": value for key, value in self.counts.items()})
        log_dict["retention/weight"] = self.retention_weight
        log_dict["retention/loss"] = current["loss_sum"] / self.batches
        log_dict["retention/action_mse_normalized"] = current["frame_loss_sum"] / max(1, current["valid_frames"])
        step = self.parent_updates + self.state.global_step
        if self.state.global_step == 1 or step % 100 == 0:
            write(
                self.out / f"retention-{step}.json",
                dict(
                    update=step,
                    parent_updates=self.parent_updates,
                    parent=self.parent_sha,
                    arm=self.arm,
                    retention_weight=self.retention_weight,
                    **self.anchor_metadata,
                    **self.counts,
                ),
            )
