"""Small closed-loop training backend using the official MuJoCo serial model."""

from collections import deque
from pathlib import Path
import tempfile
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
import joblib
from pm01.paths import DATA, WORK, write
from pm01.evaluate import SDKWalk, build_references, settings
from pm01.plant import advance
from pm01.models import build, project


class Episode:
    def __init__(self, refs, weights, rng, speed_command=None, randomize_gains=False):
        self.cfg = settings()
        self.speed_command = speed_command
        self.sdk = SDKWalk(self.cfg)
        self.gains = [self.sdk.kd.copy()]
        if randomize_gains:
            from pm01.paths import SDK
            from omegaconf import OmegaConf

            spec = OmegaConf.load(
                SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
            )
            self.gains.append(self.sdk.kd.clip(*spec.joint_override_converter_param.damping_clamp))
        self.refs, self.keys, self.rng = refs, list(refs), rng
        self.weights = np.array([weights[k] for k in self.keys], dtype=float)
        self.weights /= self.weights.sum()

    def reset(self):
        key = self.rng.choice(self.keys, p=self.weights)
        original = self.refs[key]
        # Choose a contiguous episode, including the zero-time start half of the time.
        self.t = (
            0
            if self.rng.random() < 0.5
            else self.rng.integers(max(1, len(original["dof_pos"]) - 2))
        )
        self.sdk.kd = (
            self.gains[self.rng.integers(len(self.gains))] if len(self.gains) > 1 else self.gains[0]
        )
        self.key = key
        self.ref = original
        pose = {k: v[self.t :] for k, v in original.items()}
        self.data = self.sdk.init(pose)
        self.ema = float(original["root_pos_w"][self.t, 2])
        self.hist = [deque(maxlen=10) for _ in range(5)]
        delay = self.rng.choice(3, p=[0.5, 0.3, 0.2])
        self.fifo = deque(self.data.qpos[self.sdk.q].copy() for _ in range(delay))
        self.prev = np.zeros(24)
        return self.obs()

    def obs(self):
        return self.sdk.observations(self.data, self.ref, self.t, self.prev, self.hist)

    def tracking_reward(self, errors):
        target = self.ref["dof_pos"][self.t]
        joint_mse = np.mean((self.data.qpos[self.sdk.q] - target) ** 2)
        return float(
            np.exp(-joint_mse / 0.1)
            + np.exp(-(errors["foot_pos_xyz"] ** 2) / 0.01)
            + np.exp(-errors["anchor_ori_full"] / 0.4)
        )

    def step(self, action):
        self.prev = np.clip(action, -20, 20)
        advance(self.sdk, self.data, self.prev, self.fifo)
        errors = self.sdk.errors(self.data, self.ref, self.t)
        reward = self.tracking_reward(errors)
        if self.speed_command and self.key in self.speed_command:
            speed, heading = self.speed_command[self.key]
            forward = self.data.qvel[:2] @ np.array([np.cos(heading), np.sin(heading)])
            reward += float(np.exp(-(((speed - forward) / 0.4) ** 2)))
        self.ema = 0.9 * self.ema + 0.1 * float(self.ref["root_pos_w"][self.t, 2])
        terms = self.cfg.manager_env.terminations
        failed = False
        for key, error in errors.items():
            params = terms[key].params
            low = (
                params.get("threshold_adaptive", False) and self.ema < params.root_height_threshold
            )
            failed |= error > (params.down_threshold if low else params.threshold)
        self.t += 1
        done = failed or self.t >= len(self.ref["dof_pos"])
        return (self.reset() if done else self.obs()), reward - 2 * failed, done


def batch(obs):
    return {k: torch.cat([row[k] for row in obs]) for k in obs[0]}


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train(
    stage,
    total,
    envs,
    out,
    group,
    project_name,
    enabled,
    seed,
    save_every,
    *,
    bank=None,
    weights=None,
    warmstart=None,
    speed_command=None,
    retain=False,
    tracker_predictions=None,
    keep_steps=(),
    reference_action_teacher=False,
):
    import wandb
    from pm01.paths import read

    if reference_action_teacher and (tracker_predictions is None or not retain or not warmstart):
        raise ValueError("Paired action supervision needs tracker inputs and a frozen parent")
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    data = joblib.load(bank or DATA / "train.pkl", mmap_mode="r")
    weights = weights or {
        r["key"]: r["weight"]
        for r in read(DATA / "manifest.json")["clips"]
        if r["split"] == "train"
    }
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(settings(), Path(tmp), data)
    episode_type = Episode
    if tracker_predictions is not None:
        from pm01.tracker_physical_training import TrackerEpisode, attach_predictions

        episode_type = TrackerEpisode

        attach_predictions(refs, tracker_predictions)
    plants = [episode_type(refs, weights, rng, speed_command, retain) for _ in range(envs)]
    obs = batch([plant.reset() for plant in plants])
    actor = build(stage != "teacher")
    policy_module = actor
    arm_tracking = {}
    actor.std.requires_grad_(False)
    if stage == "distill":
        teacher = build(False)
        teacher.load_state_dict(
            torch.load(WORK / "teacher/last.pt", map_location="cpu", weights_only=True)["policy"]
        )
        teacher.requires_grad_(False).eval()
        project(actor, settings().algo.config.actor.backbone)
    elif warmstart:
        state = torch.load(warmstart, map_location="cpu", weights_only=True, mmap=True)
        actor.load_state_dict(state["policy"] if "policy" in state else state["policy_state_dict"])
        actor.actor_module.encoders.requires_grad_(False)
        if "arm_tracking" in state:
            from pm01.arm_tracking import ArmHeight, ArmPolicy

            parameters = state["arm_tracking"]
            actor = ArmPolicy(actor, ArmHeight(parameters["geometry"], parameters["gain"]))
            arm_tracking["arm_tracking"] = parameters
    elif stage == "finetune":
        actor.load_state_dict(
            torch.load(WORK / "distill/last.pt", map_location="cpu", weights_only=True)["policy"]
        )
        actor.actor_module.encoders.requires_grad_(False)
    anchor = None
    if retain:
        if not warmstart:
            raise ValueError("Retention needs a parent controller")
        from copy import deepcopy

        anchor = deepcopy(actor).requires_grad_(False).eval()
        actor.requires_grad_(False)
        actor.actor_module.decoders["g1_dyn"].module[-1].requires_grad_(True)
    critic = nn.Sequential(nn.Linear(1410, 128), nn.Tanh(), nn.Linear(128, 1))
    params = [p for p in actor.parameters() if p.requires_grad] + list(critic.parameters())
    opt = torch.optim.Adam(params, lr=1e-5 if stage in ("finetune", "running", "tracker") else 1e-4)

    def values(o):
        return critic(torch.cat([o["actor_obs"], o["tokenizer"][..., 1:]], dim=-1)).reshape(-1)

    def checkpoint(step, name):
        save(
            out / name,
            dict(
                policy=policy_module.state_dict(),
                critic=critic.state_dict(),
                optimizer=opt.state_dict(),
                updates=step,
                **arm_tracking,
            ),
        )

    offset = 0
    if (out / "last.pt").exists():
        prior = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        torch.testing.assert_close(
            prior.get("arm_tracking"), arm_tracking.get("arm_tracking"), atol=0.0, rtol=0.0,
            msg="SDK resume checkpoint and training parent have different arm calibration",
        )
        policy_module.load_state_dict(prior["policy"])
        critic.load_state_dict(prior["critic"])
        opt.load_state_dict(prior["optimizer"])
        offset = prior["updates"]
    else:
        checkpoint(0, "initial.pt")
    with wandb.init(
        project=project_name,
        group=group,
        name="pm01-sdk-" + stage,
        dir=str(out),
        mode="online" if enabled else "disabled",
    ) as run:
        for i in range(offset + 1, total + 1):
            observations = []
            actions = []
            logp = []
            old_values = []
            rewards = []
            masks = []
            labels = []
            reference_tokens = []
            for _ in range(24):
                with torch.no_grad():
                    mean = actor(obs).reshape(envs, 24)
                    dist = Normal(mean, 0.2)
                    act = dist.sample()
                    if stage == "distill":
                        label = teacher(obs).reshape(envs, 24)
                        labels.append(label)
                        act = torch.where(
                            torch.rand(envs, 1) < max(0.05, 1 - (i - 1) / total), label, mean
                        )
                    observations.append(obs)
                    if reference_action_teacher:
                        reference_tokens.append(torch.cat([plant.paired_reference_token for plant in plants]))
                    actions.append(act)
                    logp.append(dist.log_prob(act).sum(-1))
                    old_values.append(values(obs))
                    res = [plant.step(a) for plant, a in zip(plants, act.numpy(), strict=True)]
                    obs = batch([r[0] for r in res])
                    rewards.append(torch.tensor([r[1] for r in res], dtype=torch.float32))
                    masks.append(torch.tensor([not r[2] for r in res], dtype=torch.float32))
            states = batch(observations)
            if stage == "distill":
                loss = nn.functional.smooth_l1_loss(
                    actor(states).reshape(-1, 24), torch.cat(labels)
                )
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
            else:
                with torch.no_grad():
                    following = values(obs)
                    gae = torch.zeros_like(following)
                    advantages = []
                    for v, r, m in reversed(list(zip(old_values, rewards, masks, strict=True))):
                        gae = r + 0.99 * m * following - v + 0.99 * 0.95 * m * gae
                        advantages.append(gae)
                        following = v
                    adv = torch.cat(advantages[::-1])
                    ret = adv + torch.cat(old_values)
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                a = torch.cat(actions)
                lp = torch.cat(logp)
                parent_action = None
                if anchor is not None:
                    teacher_states = states
                    if reference_action_teacher:
                        teacher_states = {**states, "tokenizer": torch.cat(reference_tokens)}
                    with torch.no_grad():
                        parent_action = anchor(teacher_states).reshape(-1, 24)
                for _ in range(3):
                    prediction = actor(states).reshape(-1, 24)
                    ratio = (Normal(prediction, 0.2).log_prob(a).sum(-1) - lp).exp()
                    loss = (
                        -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                        + 0.25 * (values(states) - ret).square().mean()
                    )
                    if parent_action is not None:
                        difference = prediction - parent_action
                        loss = loss + 2 * (difference / 0.2).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                    opt.step()
            run.log(
                dict(
                    update=i,
                    mean_reward=float(torch.stack(rewards).mean()),
                    loss=float(loss.detach()),
                    **(dict(paired_action_mse=float(difference.detach().square().mean()),
                            paired_teacher_frames=i * envs * 24) if reference_action_teacher else {}),
                )
            )
            if i % save_every == 0 or i == total:
                checkpoint(i, "last.pt")
                write(out / "progress.json", dict(updates=i, rollout_frames=i * envs * 24))
            if i in keep_steps:
                checkpoint(i, f"step-{i}.pt")
        write(
            out / "complete.json", dict(updates=total, wandb_url=run.url, backend="sdk", rollout=24)
        )
