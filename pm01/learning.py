"""Isaac Lab PPO, episode-wise command latency and stage boundary checkpoints."""

import os
from pathlib import Path

import torch
from transformers import TrainerCallback

from gear_sonic.trl.trainer.ppo_trainer_aux_loss import TRLAuxLossPPOTrainer
from pm01.delay import TargetDelay
from pm01.paths import DATA, WORK, read, write


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def setup_env(env, seed, *, uniform_delay=False, walk_sampling=None, motion_data=DATA):
    robot = env.env.scene["robot"]
    if (
        abs(env.env.step_dt - 0.02) > 1e-8
        or robot.joint_names != env.env.action_manager.get_term("joint_pos")._joint_names
    ):
        raise ValueError("Incorrect control clock or action order")
    sdk = read(WORK / "assets/sdk_drive.json")
    names = robot.joint_names
    if set(names) != set(sdk["passive"]):
        raise ValueError("SDK and Isaac joint names differ")
    kd = robot.data.joint_damping.clone()
    clamp = sdk["damping_clamp"]
    kd[1::2] = kd[1::2].clamp(*clamp)
    (drive,) = robot.actuators.values()
    if not drive.is_implicit_model or drive.damping.shape != kd.shape:
        raise ValueError("Expected one implicit actuator group for all EDU joints")
    drive.damping.copy_(kd)
    robot.write_joint_damping_to_sim(kd)
    view = robot.root_physx_view
    torch.testing.assert_close(view.get_dof_dampings().to(kd.device), kd, rtol=0, atol=1e-5)
    friction = view.get_dof_friction_properties().clone().to(kd.device)
    passive = friction[:, :, 2].clone()
    sdk_passive = kd.new_tensor([sdk["passive"][name] for name in names])
    passive[2::4] = sdk_passive
    passive[3::4] = sdk_passive
    robot.write_joint_viscous_friction_coefficient_to_sim(passive)
    actual = view.get_dof_friction_properties().to(kd.device)
    torch.testing.assert_close(actual[:, :, 2], passive, rtol=0, atol=1e-6)
    torch.testing.assert_close(actual[:, :, :2], friction[:, :, :2], rtol=0, atol=1e-6)
    records = dict(
        envs=len(kd),
        joint_names=list(names),
        sdk_passive=sdk_passive.tolist(),
        counts=[len(kd[i::4]) for i in range(4)],
        verified=True,
    )
    write(Path(os.environ["PM01_STAGE_DIR"]) / "drive_profiles.json", records)
    delay = TargetDelay(robot.data.joint_pos, seed, uniform=uniform_delay, count_frames=bool(walk_sampling))
    delay.install(env)
    lib = env.motion_command.motion_lib
    lib.load_all_motions()
    manifest = read(motion_data / "manifest.json")
    rows = {
        r["key"]: r["weight"]
        for r in manifest["clips"]
        if r["split"] == "train"
    }
    if set(rows) != set(lib.curr_motion_keys):
        raise ValueError("Motion sampling manifest does not match training library")
    if walk_sampling:
        from pm01.walk_sampling import training_walks

        original = training_walks(manifest)
        revised = walk_sampling["weights"]
        if revised.keys() != original.keys() or abs(sum(revised.values()) - sum(original.values())) > 1e-8:
            raise ValueError("Walking keys or total sampling weight changed")
        rows.update(revised)
    weights = lib._sampling_batch_prob.new_tensor([rows[k] for k in lib.curr_motion_keys])
    weights /= weights.sum()
    lib._sampling_batch_prob = weights
    lib._sampling_prob[lib._curr_motion_ids] = weights
    return delay


class Trainer(TRLAuxLossPPOTrainer):
    def create_optimizer(self):
        if self.optimizer is None and os.environ["PM01_STAGE"] == "finetune":
            policy = self.model.policy
            policy.load_state_dict(
                torch.load(WORK / "distill/last.pt", map_location="cpu", weights_only=True)[
                    "policy"
                ],
                strict=True,
            )
            policy.actor_module.encoders.requires_grad_(False)
            policy.std.requires_grad_(False)
        return super().create_optimizer()


class StageCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kw):
        self.out = Path(os.environ["PM01_STAGE_DIR"])
        plan = self.out / "continuation.json"
        inputs = read(plan)["inputs"] if os.environ["PM01_STAGE"] == "teacher" and plan.is_file() else {}
        motion_data = DATA
        walk_sampling = inputs.get("walk_sampling")
        if inputs.get("walk_windows"):
            from pm01.walk_sampling import training_walks

            motion_data = Path(os.environ["PM01_WALK_DATA"])
            walk_sampling = {"weights": training_walks(read(motion_data / "manifest.json"))}
        self.delay = setup_env(
            kw["env"], args.seed, uniform_delay=inputs.get("delay_profile") == "uniform",
            walk_sampling=walk_sampling, motion_data=motion_data,
        )
        self.walk_counts = None
        if walk_sampling:
            from pm01.walk_sampling import install_counts

            self.walk_counts = install_counts(kw["env"], walk_sampling["weights"])
        import wandb

        self.segment = int(os.environ["PM01_TEACHER_SEGMENT"]) if "PM01_TEACHER_SEGMENT" in os.environ else None
        run_id = os.environ["PM01_GROUP"] + "-" + os.environ["PM01_STAGE"]
        if self.segment is not None:
            run_id += f"-until-{self.segment}"
        self.run = wandb.init(
            project=os.environ["PM01_PROJECT"],
            group=os.environ["PM01_GROUP"],
            id=run_id,
            resume="allow",
            dir=str(self.out),
            name="pm01-" + os.environ["PM01_STAGE"],
            mode="online" if os.environ["PM01_WANDB"] == "1" else "disabled",
        )
        self.finished = False
        self.offset = 0
        if (self.out / "last.pt").exists():
            p = torch.load(self.out / "last.pt", weights_only=True, map_location="cpu")
            kw["model"].policy.load_state_dict(p["policy"])
            kw["model"].value_model.load_state_dict(p["critic"])
            kw["optimizer"].load_state_dict(p["optimizer"])
            kw["lr_scheduler"].load_state_dict(p["scheduler"])
            self.offset = p["updates"]
            if self.delay.frame_counts is not None and self.offset > inputs["parent_updates"]:
                self.delay.frame_counts.copy_(p["delay_frame_counts"])
                if self.walk_counts is not None:
                    self.walk_counts.copy_(p["walk_counts"])
        else:
            self.persist(0, kw, "initial.pt")

    def persist(self, step, kw, name):
        checkpoint = dict(
            policy=kw["model"].policy.state_dict(),
            critic=kw["model"].value_model.state_dict(),
            optimizer=kw["optimizer"].state_dict(),
            scheduler=kw["lr_scheduler"].state_dict(),
            updates=step,
        )
        if self.delay.frame_counts is not None:
            checkpoint["delay_frame_counts"] = self.delay.frame_counts.cpu()
        if self.walk_counts is not None:
            checkpoint["walk_counts"] = self.walk_counts.cpu()
        save(self.out / name, checkpoint)

    def on_step_end(self, args, state, control, **kw):
        step = self.offset + state.global_step
        if step % int(os.environ["PM01_SAVE_EVERY"]) == 0:
            self.persist(step, kw, "last.pt")
            keep = int(os.environ.get("PM01_KEEP_EVERY", "0"))
            if keep and step % keep == 0:
                # persist() replaces last.pt atomically. Its previous inode stays immutable.
                snapshot = self.out / f"update-{step}.pt"
                if not snapshot.exists():
                    os.link(self.out / "last.pt", snapshot)
        write(self.out / "progress.json", dict(updates=step))
        if state.global_step >= state.max_steps:
            self.on_train_end(args, state, control, **kw)

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and hasattr(self, "run"):
            step = self.offset + state.global_step
            metrics = dict(update=step, **logs)
            if self.delay.frame_counts is not None and step % 100 == 0:
                for delay_ms, count in zip((0, 20, 40), self.delay.frame_counts.tolist()):
                    metrics[f"teacher/frames_{delay_ms}ms"] = count
                if self.walk_counts is not None:
                    draws, frames = self.walk_counts[:, 1:].sum(dim=1).tolist()
                    metrics.update(training_walk_draws=draws, training_walk_frames=frames)
            self.run.log(metrics)

    def on_train_end(self, args, state, control, **kw):
        if self.finished:
            return
        self.finished = True
        step = self.offset + state.global_step
        self.persist(step, kw, "last.pt")
        from pm01.teacher_segments import record_end

        record_end(self.out, step, self.run.url, self.segment, int(os.environ.get("PM01_TOTAL", step)))
        self.run.finish()
