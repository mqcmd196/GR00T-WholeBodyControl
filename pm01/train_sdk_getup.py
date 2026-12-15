"""Train a stand-up teacher with PPO directly in independent official SDK simulators."""

import argparse
from collections import Counter
import os
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from pm01.evaluate import settings
from pm01.floor_contact_state import GROUPS as CONTACT_GROUPS
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.sdk_getup_batch import SDKBatch
from pm01.sdk_getup_contact_demos import load as load_contact_demos
from pm01.sdk_getup_policy import Getup, policy_state, posture_reward, sdk_action
from pm01.sdk_getup_starts import FloorStarts


def advantages(rewards, values, following, end):
    acc = torch.zeros_like(rewards[0])
    result = torch.empty_like(rewards)
    for t in reversed(range(len(rewards))):
        # Bootstrap the continuing task at the real pre-reset state, then cut the sampled trajectory.
        acc = rewards[t] + 0.99 * following[t] - values[t] + 0.99 * 0.95 * (~end[t]) * acc
        result[t] = acc
    return result


def demo_indices(rng, lengths, n):
    sources = rng.integers(len(lengths), size=n)
    return (np.cumsum(lengths) - lengths)[sources] + (rng.random(n) * lengths[sources]).astype(int)


class Starts:
    def __init__(self, source, rng, extra=None):
        self.rng = rng
        self.roll = source["roll"]
        self.knee = source["knee"]
        self.qpos = source["qpos"]
        self.qvel = source["qvel"]
        self.prev = source["previous"]
        self.lengths = source["lengths"]
        self.resets = Counter()
        self.env_frames = Counter()
        self.extra = extra

    def reset(self, batch, ids, groups, late):
        for i in ids:
            draw = self.rng.random()
            if draw < (0.55 if late else 0.30):
                group = "roll"
            elif draw < (0.80 if late else 0.60):
                group = "knee"
            else:
                group = "demo"
            groups[i] = group
            self.resets[group] += 1
            if group == "demo":
                if self.extra is not None:
                    self.extra.ids[i] = -1
                j = demo_indices(self.rng, self.lengths, 1)[0]
                batch.reset_one(i, self.qpos[j], self.qvel[j], self.prev[j].clip(-20, 20))
            else:
                bank = self.roll if group == "roll" else self.knee
                q = bank[self.rng.integers(len(bank))].copy()
                if self.extra is not None:
                    q = self.extra.choose(i, group, q)
                delta = Rotation.from_rotvec(np.r_[self.rng.normal(0, 0.012, 2), 0])
                q[3:7] = (delta * Rotation.from_quat(q[3:7], scalar_first=True)).as_quat(scalar_first=True)
                q[batch.sdk.q] = np.clip(q[batch.sdk.q] + self.rng.normal(0, 0.015, 24), *batch.sdk.limits)
                batch.reset_one(i, q, np.zeros(batch.sdk.m.nv), np.zeros(24))


def save(path, net, opt, step, spec, bc_error, base_updates=0):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            updates=step,
            cumulative_updates=base_updates + step,
            dataset=spec["dataset"],
            bc_error=bc_error,
        ),
        tmp,
    )
    tmp.replace(path)


def restore(checkpoint, net, opt, dataset):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["dataset"] != dataset or ck["updates"] < 1 or not ck["optimizer"]["state"]:
        raise ValueError("Expected a trained checkpoint on the same dataset")
    weights = ck["model"]
    for key in ("actor.0.weight", "value.0.weight"):
        extra = net.state_dict()[key].shape[1] - weights[key].shape[1]
        if extra != 0 and (weights[key].shape[1], extra) not in ((80, 3), (80, 5), (85, 3)):
            raise ValueError("Incompatible observation columns")
        weights[key] = F.pad(weights[key], (0, extra))
    net.load_state_dict(weights)
    opt.load_state_dict(ck["optimizer"])
    for param in (net.actor[0].weight, net.value[0].weight):
        for key in ("exp_avg", "exp_avg_sq"):
            old = opt.state[param][key]
            opt.state[param][key] = F.pad(old, (0, param.shape[1] - old.shape[1]))
    return ck.get("cumulative_updates", ck["updates"])


def configure_training_collision(model, implementation):
    if implementation == "libccd":
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    elif implementation != "sdk":
        raise ValueError(f"Unknown training collision implementation: {implementation}")


def checkpoint_schedule(updates, requested):
    milestones = range(400, updates + 1, 400) if requested is None else requested
    if any(step < 1 or step > updates for step in milestones):
        raise ValueError("Checkpoint outside the training interval")
    return sorted({0, updates, *milestones})


def train(
    work,
    updates,
    envs,
    rollout,
    threads,
    bc_steps,
    device,
    publish,
    resume_checkpoint=None,
    braking=False,
    floor_starts=None,
    contact_demos=None,
    diagnostic_updates=(),
    training_collision="sdk",
    checkpoint_updates=None,
    contact_velocity=False,
):
    diagnostic_updates = set(diagnostic_updates)
    if any(t < 1 or t > updates for t in diagnostic_updates):
        raise ValueError("Diagnostic update outside the training run")
    if contact_velocity and not contact_demos:
        raise ValueError("The contact-velocity observation requires paired bilateral contact demonstrations")
    if contact_demos and braking:
        raise ValueError("Select one extended observation layout")
    if min(updates, envs, rollout, threads) < 1 or envs * rollout < 8 or bc_steps < 0:
        raise ValueError("Expected positive resources and at least eight samples")
    if (resume_checkpoint is None) != (bc_steps > 0) or (braking and resume_checkpoint is None):
        raise ValueError("Use imitation for an initial run, or --bc-steps 0 with a trained checkpoint")
    cp = checkpoint_schedule(updates, checkpoint_updates)
    if (work / "train-started.json").exists():
        raise FileExistsError("Training run already started")
    spec = read(work / "dataset.json")
    if spec["dataset"] != digest(work / "dataset.npz") or spec["independent_test_used"]:
        raise ValueError("Training dataset changed")
    with np.load(work / "dataset.npz", allow_pickle=False) as f:
        source = {k: f[k] for k in f.files}
    rng = np.random.default_rng(7569501)
    torch.manual_seed(7569501)
    torch.set_num_threads(1)
    sdk = robot(settings())
    configure_training_collision(sdk.m, training_collision)
    if source["names"].tolist() != sdk.names:
        raise ValueError("Joint order mismatch")
    extra_starts = FloorStarts(floor_starts, spec["dataset"], sdk, envs) if floor_starts else None
    start_bank = digest(floor_starts / "bank.json") if floor_starts else None
    batch = SDKBatch(
        sdk, envs, threads, work / "native", include_planar=braking, include_contacts=bool(contact_demos)
    )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Missing allocated GPU")
    samples, labels = [torch.as_tensor(source[k], device=device) for k in ("obs", "labels")]
    if samples.shape != (len(labels), 80) or len(samples) != spec["frames"]:
        raise ValueError("Unpaired physical labels")
    if contact_demos:
        loads = load_contact_demos(contact_demos, spec["dataset"], len(samples))
        samples = torch.cat((samples, torch.as_tensor(loads, device=device, dtype=samples.dtype)), dim=-1)
    if braking or contact_velocity:
        base = Rotation.from_quat(source["qpos"][:, 3:7], scalar_first=True)
        velocity = source["qvel"][:, :3].copy()
        velocity[:, 2] = 0
        extra = torch.as_tensor(base.inv().apply(velocity), device=device, dtype=samples.dtype)
        samples = torch.cat((samples, extra), dim=-1)

    net = Getup(inputs=samples.shape[1]).to(device)
    contact_hash = digest(contact_demos / "contacts.json") if contact_demos else None

    def demo(n):
        index = demo_indices(rng, source["lengths"], n)
        return samples[index], labels[index]

    run = None
    if publish:
        import wandb

        run = wandb.init(
            project="GEAR_SONIC_PM01_EDU",
            group="pm01-command-recovery",
            id=f"pm01-sdk-direct-getup-{os.environ['SLURM_JOB_ID']}",
            name="SDK get-up with standing braking" if braking else "Native SDK direct floor-to-stand PPO",
            dir=str(work),
            resume="never",
            config=dict(
                envs=envs,
                rollout=rollout,
                updates=updates,
                threads=threads,
                bc_steps=bc_steps,
                dataset=spec["dataset"],
                braking=braking,
                contact_velocity=contact_velocity,
                contact_demonstrations=contact_hash,
                training_collision=training_collision,
                floor_starts=start_bank,
                parent=digest(resume_checkpoint) if resume_checkpoint else None,
            ),
        )
    started = time.monotonic()
    write(
        work / "train-started.json",
        dict(
            envs=envs,
            updates=updates,
            rollout=rollout,
            threads=threads,
            device=device,
            gpu=torch.cuda.get_device_name() if device == "cuda" else None,
            wandb=run.url if run else None,
            demonstrations=len(spec["sources"]),
            frames=spec["frames"],
            dataset=spec["dataset"],
            parent=digest(resume_checkpoint) if resume_checkpoint else None,
            actor_inputs=samples.shape[1],
            contact_velocity=contact_velocity,
            training_collision=training_collision,
            physics_disableflags=int(sdk.m.opt.disableflags),
            checkpoint_updates=cp,
            contact_demonstrations=contact_hash,
            floor_starts=start_bank,
        ),
    )
    try:
        opt = torch.optim.Adam(net.parameters(), lr=2e-4)
        base_updates = 0
        if resume_checkpoint is not None:
            base_updates = restore(resume_checkpoint, net, opt, spec["dataset"])
        else:
            opt = torch.optim.Adam(net.actor.parameters(), lr=5e-4)
        probe = torch.arange(0, len(samples), 4, device=device)
        with torch.no_grad():
            before = F.mse_loss(net.actor(samples[probe]), labels[probe]).item()
        for t in range(bc_steps):
            x, y = demo(256)
            loss = F.smooth_l1_loss(net.actor(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.actor.parameters(), 1)
            opt.step()
        with torch.no_grad():
            after = F.mse_loss(net.actor(samples[probe]), labels[probe]).item()
        if not np.isfinite(after):
            raise RuntimeError("Nonfinite imitation warm start")
        if resume_checkpoint is None:
            opt = torch.optim.Adam(net.parameters(), lr=2e-4)
        else:
            # Pair reset draws and exploration noise across differently sized input layers.
            rng = np.random.default_rng(723001)
            torch.manual_seed(723001)
        save(work / "update-0.pt", net, opt, 0, spec, after, base_updates)
        write(
            work / "bc.json",
            dict(
                steps=bc_steps,
                physical_action_mse_before=before,
                physical_action_mse_after=after,
                units="rad^2",
                split="sample of training frames",
            ),
        )
        starts = Starts(source, rng, extra_starts)
        groups = np.full(envs, "", dtype="<U5")
        age = np.zeros(envs, int)
        starts.reset(batch, range(envs), groups, resume_checkpoint is not None)
        # Stagger the first time limit without skipping any physics from reset.
        horizon = rng.integers(140, 281, envs)
        state = torch.as_tensor(batch.step(), device=device)
        loaded_frames = np.zeros(5, dtype=np.int64)
        moving_frames = 0
        for update in range(1, updates + 1):
            trajectory = []
            stable_ticks = 0
            standing_speed_sum = 0.0
            slow_standing_ticks = 0
            total_reward = 0.0
            net.eval()
            with torch.no_grad():
                for t in range(rollout):
                    policy_obs = policy_state(state, contact_velocity=contact_velocity)
                    dist = net.distribution(policy_obs)
                    act = dist.sample()
                    cmds = sdk_action(sdk, act.cpu().numpy())
                    measured = batch.step(cmds)
                    if extra_starts is not None:
                        extra_starts.observe(measured, age)
                    after_step = torch.as_tensor(measured, device=device)
                    reward, stable = posture_reward(
                        after_step, state, after_step[:, 48:72], state[:, 48:72], braking=braking
                    )
                    stable_ticks += stable.sum().item()
                    standing_speed_sum += (stable * after_step[:, 86]).sum().item()
                    slow_standing_ticks += (stable & (after_step[:, 86] <= 0.10)).sum().item()
                    total_reward += reward.sum().item()
                    names, counts = np.unique(groups, return_counts=True)
                    starts.env_frames.update(dict(zip(names.tolist(), counts.tolist(), strict=True)))
                    age += 1
                    done = age >= horizon
                    trajectory.append(
                        (
                            policy_obs,
                            act,
                            dist.log_prob(act).sum(-1),
                            net.value(policy_obs).flatten(),
                            reward,
                            net.value(policy_state(after_step, contact_velocity=contact_velocity)).flatten(),
                            torch.from_numpy(done.copy()).to(device),
                        )
                    )
                    ids = np.flatnonzero(done)
                    if len(ids):
                        starts.reset(batch, ids, groups, resume_checkpoint is not None or update > updates // 4)
                        age[ids] = 0
                        horizon[ids] = 280
                        state = torch.as_tensor(batch.step(), device=device)
                    else:
                        state = after_step
            ob, act, old_log, val, r, next_val, done = map(torch.stack, zip(*trajectory, strict=True))
            adv = advantages(r, val, next_val, done)
            returns = (adv + val).flatten()
            adv = adv.flatten()
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
            n = envs * rollout
            ob = ob.reshape(n, -1)
            act = act.reshape(n, -1)
            old_log = old_log.flatten()
            if contact_demos:
                loaded_frames += (ob[:, 80:85].abs() >= 0.10).sum(dim=0).cpu().numpy()
            if contact_velocity:
                speeds = ob[:, 85:88].norm(dim=1)
                moving_frames += (speeds > 0.10).sum().item()
            net.train()
            for _ in range(4):
                for ids in torch.randperm(n, device=device).tensor_split(8):
                    dist = net.distribution(ob[ids])
                    logratio = dist.log_prob(act[ids]).sum(-1) - old_log[ids]
                    ratio = logratio.exp()
                    pg = -torch.minimum(ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids]).mean()
                    value = F.mse_loss(net.value(ob[ids]).flatten(), returns[ids])
                    x, y = demo(128)
                    anchor = F.smooth_l1_loss(net.actor(x), y)
                    loss = pg + 0.5 * value + 0.25 * anchor - 0.002 * dist.entropy().mean()
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite PPO loss")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.8)
                    opt.step()
            progress = dict(
                update=update,
                steps=update * n,
                frames=dict(starts.env_frames),
                resets=dict(starts.resets),
                reward=total_reward / n,
                upright_feet_only_fraction=stable_ticks / n,
                action_std=float(net.log_std.detach().clamp(-3.5, 0).exp().mean()),
                cumulative_updates=base_updates + update,
                stable_ticks=stable_ticks,
                slow_standing_ticks=slow_standing_ticks,
                standing_speed_m_s=standing_speed_sum / stable_ticks if stable_ticks else None,
                elapsed_s=time.monotonic() - started,
            )
            if update == 1 or update % 10 == 0 or update in cp or update in diagnostic_updates:
                if extra_starts is not None:
                    progress["extra_start_draws"] = int(extra_starts.draws.sum())
                    progress["extra_start_frames"] = int(extra_starts.frames.sum())
                if contact_demos:
                    progress["contact_loaded_frames"] = dict(
                        zip(CONTACT_GROUPS, loaded_frames.tolist(), strict=True)
                    )
                    progress["contact_actor_column_norm"] = (
                        net.actor[0].weight[:, 80:85].detach().norm(dim=0).tolist()
                    )
                    progress["contact_value_column_norm"] = (
                        net.value[0].weight[:, 80:85].detach().norm(dim=0).tolist()
                    )
                if contact_velocity:
                    progress["planar_moving_frames"] = moving_frames
                    progress["planar_speed_rms_m_s"] = speeds.square().mean().sqrt().item()
                    progress["planar_actor_column_norm"] = (
                        net.actor[0].weight[:, 85:].detach().norm(dim=0).tolist()
                    )
                    progress["planar_value_column_norm"] = (
                        net.value[0].weight[:, 85:].detach().norm(dim=0).tolist()
                    )
                write(work / "progress.json", progress)
                if run:
                    run.log(progress, step=update)
            if update in diagnostic_updates and update not in cp:
                folder = work / "diagnostics"
                folder.mkdir(exist_ok=True)
                save(folder / f"update-{update}.pt", net, opt, update, spec, after, base_updates)
                write(folder / f"progress-{update}.json", progress)
            if update in cp:
                if extra_starts is not None:
                    write(work / f"floor-starts-{update}.json", extra_starts.metrics())
                save(work / f"update-{update}.pt", net, opt, update, spec, after, base_updates)
                write(work / f"progress-{update}.json", progress)
        write(
            work / "complete.json",
            dict(
                **progress,
                checkpoints={str(i): digest(work / f"update-{i}.pt") for i in cp},
                wandb=run.url if run else None,
            ),
        )
    except BaseException:
        if run:
            run.finish(exit_code=1)
        raise
    if run:
        run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--updates", type=int, default=1600)
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--rollout", type=int, default=32)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--bc-steps", type=int, default=1500)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--publish", action="store_true")
    p.add_argument("--resume-checkpoint", type=Path)
    p.add_argument("--braking", action="store_true")
    p.add_argument(
        "--contact-velocity",
        action="store_true",
        help="Append measured horizontal root velocity in the pelvis frame to the bilateral contact input",
    )
    p.add_argument("--floor-starts", type=Path, help="Physically measured additional stationary training starts")
    p.add_argument(
        "--contact-demos",
        type=Path,
        help="Paired named contact loads for supervised demonstrations and live SDK policy input",
    )
    p.add_argument(
        "--diagnostic-updates",
        nargs="+",
        type=int,
        default=(),
        help="Save additional model, Adam and progress snapshots for failure diagnosis",
    )
    p.add_argument(
        "--training-collision",
        choices=("sdk", "libccd"),
        default="sdk",
        help="Convex collision implementation for PPO rollouts",
    )
    p.add_argument(
        "--checkpoint-updates",
        type=int,
        nargs="+",
        help="Probe at these local updates plus start and finish; defaults to every 400",
    )
    train(**vars(p.parse_args()))
