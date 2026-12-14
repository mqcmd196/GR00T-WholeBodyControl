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
            self.demo_batches = 0
            self.demo_mse = torch.zeros((), device=self.accelerator.device)
        return super().create_optimizer()

    def _compute_loss(self, forward_results, mb_rollout_data):
        result = super()._compute_loss(forward_results, mb_rollout_data)
        module = self.accelerator.unwrap_model(self.model).policy.actor_module
        x, target = self.demos.draw(self.demo_spec["frames_per_source"])
        err = module.network(x) - target
        loss = err.square().mean()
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
        log_dict["floor_demo/samples"] = per_source * len(self.demos.keys)
        if step == 1 or step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            import wandb

            if wandb.run is not None:
                wandb.run.log(
                    {
                        "demo_update": step,
                        "floor_demo/action_mse": mean,
                        "floor_demo/samples": per_source * len(self.demos.keys),
                    }
                )
            write(
                WORK / "teacher" / f"demo-loss-{step}.json",
                dict(
                    update=step,
                    batches=self.demo_batches,
                    keys=self.demos.keys,
                    samples_per_source=per_source,
                    action_mse_cumulative=mean,
                    weight=self.demo_spec["weight"],
                ),
            )
