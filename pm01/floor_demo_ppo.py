"""Train the ordinary direct teacher with PPO and supervised physical get-up examples."""

import os

import torch

from pm01.floor_demo_dataset import RecordingBatches
from pm01.learning import Trainer
from pm01.paths import WORK, read, write


class FloorDemoTrainer(Trainer):
    def create_optimizer(self):
        if self.optimizer is None:
            self.demo_spec = read(WORK / "demo-loss.json")
            self.demos = RecordingBatches(WORK / "demonstrations", self.accelerator.device, self.demo_spec["seed"])
            self.extra = None
            if self.demo_spec.get("extra_frames_per_batch", 0):
                self.extra = RecordingBatches(
                    WORK / "transfer_demonstrations", self.accelerator.device, self.demo_spec["extra_seed"]
                )
                if set(self.extra.keys).intersection(self.demos.keys):
                    raise ValueError("Additional demonstrations overlap the original recordings")
                self.extra_counts = torch.zeros_like(self.extra.lengths)
                self.group_losses = torch.zeros(2, device=self.accelerator.device)
            self.demo_batches = 0
            self.demo_mse = torch.zeros((), device=self.accelerator.device)
        return super().create_optimizer()

    def _compute_loss(self, forward_results, mb_rollout_data):
        result = super()._compute_loss(forward_results, mb_rollout_data)
        module = self.accelerator.unwrap_model(self.model).policy.actor_module
        x, target = self.demos.draw(self.demo_spec["frames_per_source"])
        base_size = len(x)
        if self.extra is not None:
            added, labels, sources = self.extra.draw_across_recordings(self.demo_spec["extra_frames_per_batch"])
            x, target = torch.cat((x, added)), torch.cat((target, labels))
            self.extra_counts.scatter_add_(0, sources, torch.ones_like(sources))
        errors = (module.network(x) - target).square()
        loss = errors.mean()
        if self.extra is not None:
            self.group_losses += torch.stack(
                (errors[:base_size].detach().mean(), errors[base_size:].detach().mean())
            )
        result["loss"] = result["loss"] + self.demo_spec["weight"] * loss
        self.demo_batches += 1
        self.demo_mse += loss.detach()
        return result

    def append_to_log_dict(self, log_dict):
        super().append_to_log_dict(log_dict)
        step = self.state.global_step
        mean = (self.demo_mse / self.demo_batches).item()
        per_source = self.demo_batches * self.demo_spec["frames_per_source"]
        log_dict["floor_demo/action_mse_cumulative"] = mean
        samples = per_source * len(self.demos.keys) + self.demo_batches * self.demo_spec.get(
            "extra_frames_per_batch", 0
        )
        log_dict["floor_demo/samples"] = samples
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            import wandb

            extra = {}
            if self.extra is not None:
                base_mse, extra_mse = (self.group_losses / self.demo_batches).tolist()
                extra = dict(
                    extra_keys=self.extra.keys,
                    extra_sample_counts=self.extra_counts.tolist(),
                    base_mse_cumulative=base_mse,
                    extra_mse_cumulative=extra_mse,
                )
            if wandb.run is not None:
                wandb.run.log(
                    {
                        "demo_update": step,
                        "floor_demo/action_mse": mean,
                        "floor_demo/samples": samples,
                    }
                )
            write(
                WORK / "teacher" / f"demo-loss-{step}.json",
                dict(
                    **extra,
                    update=step,
                    batches=self.demo_batches,
                    keys=self.demos.keys,
                    samples_per_source=per_source,
                    action_mse_cumulative=mean,
                    weight=self.demo_spec["weight"],
                ),
            )
