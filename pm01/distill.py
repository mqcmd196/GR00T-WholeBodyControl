"""Online DAgger with a fixed PM01 teacher on student-visited physical states."""

import os
from pathlib import Path
import sys


def create_imitation_env(cfg):
    from types import SimpleNamespace

    from gear_sonic.train_agent_trl import create_manager_env
    from pm01.learning import setup_env

    env = create_manager_env(cfg, "cuda:0", SimpleNamespace(headless=True))
    setup_env(env, cfg.seed)
    from gear_sonic.utils.obs_utils import get_group_term_obs_shape

    raw = env.env
    env_cfg = env.config
    observation = env.reset(flatten_dict_obs=False)
    for name, group in [("actor_obs", "policy"), ("critic_obs", "critic")]:
        env_cfg.obs.obs_dims[name] = env_cfg.robot.algo_obs_dim_dict[name] = raw.observation_space[group].shape[-1]
    for group in raw.observation_space:
        if group in ("policy", "critic"):
            continue
        shapes, names, size = get_group_term_obs_shape(observation, group)
        env_cfg.obs.group_obs_dims[group] = shapes
        env_cfg.obs.group_obs_names[group] = names
        env_cfg.obs.obs_dims[group] = env_cfg.robot.algo_obs_dim_dict[group] = size
    env_cfg.robot.actions_dim = raw.action_space.shape[-1]
    return env


def train(teacher_checkpoint=None):
    import numpy as np
    from omegaconf import OmegaConf
    import torch
    import wandb

    from pm01.learning import save
    from pm01.modalities import load_actor
    from pm01.models import build, project
    from pm01.paths import WORK, digest, read, write
    from pm01.sonic_action_imitation import train_rollout

    out = Path(os.environ["PM01_STAGE_DIR"])
    cfg = OmegaConf.load(out / "train.yaml")
    limit = int(os.environ["PM01_TOTAL"])
    fork = None
    if (out / "distillation.json").exists():
        spec = read(out / "distillation.json")["inputs"]
        fork = spec.get("fork")
        if fork and (
            spec["updates"] != limit
            or not max(1, int(0.8 * limit)) <= fork["update"] < limit
            or spec["teacher"] != digest(teacher_checkpoint or WORK / "teacher/last.pt")
            or fork["checkpoint_sha256"] != digest(out / "initial.pt")
        ):
            raise ValueError("Distillation inputs differ from the student-only fork")
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = create_imitation_env(cfg)
    env_cfg = env.config
    teacher = load_actor(teacher_checkpoint or WORK / "teacher/last.pt", student=False, env_config=env_cfg)
    teacher = teacher.requires_grad_(False).to("cuda").eval()
    student = build(True, env_cfg)
    project(student, cfg.algo.config.actor.backbone)
    student.to("cuda")
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-4)
    offset = 0
    entry = None
    checkpoint = out / "last.pt"
    if fork or checkpoint.exists():
        last = torch.load(
            checkpoint if checkpoint.exists() else out / "initial.pt", weights_only=True, map_location="cpu"
        )
        student.load_state_dict(last["policy"])
        optimizer.load_state_dict(last["optimizer"])
        offset = last["updates"]
        if fork:
            from pm01.stand_entry_replay import StandEntryReplay

            if not fork["update"] <= offset < limit or (offset > fork["update"]) != ("entry_counts" in last):
                raise ValueError("Unexpected student fork resume position")
            entry = StandEntryReplay(env.motion_command, fork, last.get("entry_counts"))
            entry.install()
        del last

    def store(name, step):
        state = dict(policy=student.state_dict(), optimizer=optimizer.state_dict(), updates=step)
        if entry is not None:
            state["entry_counts"] = entry.snapshot(step, env.env.num_envs)
            write(out / f"entry-{step}.json", state["entry_counts"])
        save(out / name, state)

    if not offset:
        store("initial.pt", 0)
    obs = env.reset()
    # A fresh simulator must not put a student-only tail back under teacher control.
    teacher_envs = torch.full((env.env.num_envs,), fork is None, device="cuda", dtype=torch.bool)
    with wandb.init(
        project=cfg.project_name,
        group=os.environ["PM01_GROUP"],
        dir=str(out),
        name="pm01-distill",
        mode="online" if cfg.use_wandb else "disabled",
    ) as run:
        if fork:
            run.config.update(dict(student_fork=fork))
        for step in range(offset + 1, limit + 1):
            probability = 0.95 * max(0.0, 1 - (step - 1) / max(1, int(0.8 * limit)))
            obs, teacher_envs, metrics = train_rollout(
                env,
                teacher,
                student,
                optimizer,
                obs,
                teacher_envs,
                teacher_probability=probability,
                teacher_pelvis=teacher.actor_module.measured_pelvis,
                teacher_contact=teacher.actor_module.contact_loads,
                observe_action=entry.observe if entry is not None else None,
            )
            if entry is not None:
                metrics.update(entry.metrics(metrics))
            run.log(dict(update=step, **metrics))
            if step % int(os.environ["PM01_SAVE_EVERY"]) == 0 or step == limit:
                store("last.pt", step)
                keep = int(os.environ.get("PM01_KEEP_EVERY", "0"))
                if keep and step % keep == 0:
                    # save() replaces last.pt atomically. Retain the immutable inode for SDK evaluation.
                    os.link(out / "last.pt", out / f"update-{step}.pt")
                write(out / "progress.json", dict(updates=step, **metrics))
        receipt = dict(updates=limit, wandb_url=run.url)
        if entry is not None:
            report = out / f"entry-{limit}.json"
            receipt.update(entry_sha256=digest(report), fork=fork)
            if cfg.use_wandb:
                run.save(str(report), base_path=str(out), policy="now")
        write(out / "complete.json", receipt)


if __name__ == "__main__":
    import argparse
    import traceback

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, help="Fixed teacher checkpoint for this stage")
    args, kit_args = parser.parse_known_args()
    sys.argv[1:] = kit_args
    app = AppLauncher(headless=True)
    try:
        train(args.teacher)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)
