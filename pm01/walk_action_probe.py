"""Search bounded leg commands on a training reference and replay them under other SDK conditions."""

import argparse
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch


class LegCorrection:
    def __init__(self, teacher, sdk, leg):
        self.teacher = teacher
        self.leg = leg
        self.scale = torch.from_numpy(sdk.scale[leg].astype("float32"))
        self.offset = None

    def at(self, obs, ref, t, data, sdk):
        action = self.teacher(obs).clone()
        action[..., self.leg] += self.offset[t] / self.scale
        return action


def score(result):
    failure = result["first_failure"]
    # Break same-frame ties using the measured foot error at the first physical failure.
    return (result["completed"], result["survival_s"], -failure["errors"]["foot_pos_xyz"] if failure else 0)


def search(key, motion, checkpoint, full_cases, seed):
    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.modalities import load_actor
    from pm01.paths import SDK

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    teacher = load_actor(checkpoint, student=False)
    with tempfile.TemporaryDirectory() as tmp:
        ref = build_references(cfg, Path(tmp), {key: motion})[key]
    steps = 200
    if len(ref["future"]) < steps:
        raise ValueError("The training reference must contain four seconds")
    leg = [i for i, name in enumerate(sdk.names) if any(joint in name for joint in ("HIP_", "KNEE_", "ANKLE_"))]
    if len(leg) != 12:
        raise ValueError("Unexpected PM01 leg mapping")
    actor = LegCorrection(teacher, sdk, leg)
    nominal = sdk.kd.copy()
    config = SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    clamped = nominal.clip(*OmegaConf.load(config).joint_override_converter_param.damping_clamp)
    zero = np.zeros((steps, len(leg)), dtype=np.float32)

    def rollout(command, ticks):
        actor.offset = torch.from_numpy(command)
        r = simulate(sdk, cfg, actor, ref, ticks, steps=steps)
        del r["velocity_xy_m_s"]
        return r

    with torch.inference_mode():
        baseline = {}
        for drive, kd in (("sdk", clamped), ("nominal", nominal)):
            sdk.kd = kd
            for ticks in range(3):
                value = rollout(zero, ticks)
                old = full_cases[drive, 20 * ticks]
                persistent = old["completed"] or round(old["survival_s"] * 50) > steps
                if value["completed"] != persistent or value["survival_s"] != min(steps / 50, old["survival_s"]):
                    raise ValueError(f"Baseline reproduction failed: {key}, {drive}, {ticks}")
                baseline[drive, 20 * ticks] = value
        sdk.kd = clamped
        rng = np.random.default_rng(seed)
        cmd = zero.copy()
        best = baseline["sdk", 40]
        history = []
        for generation in range(8):
            if best["completed"]:
                break
            # The pulse begins before the first failure, accounting for the command FIFO.
            center = max(0.0, best["survival_s"] - 0.16)
            t = np.arange(steps) / 50 - center
            pulse = np.clip(1 - np.where(t < 0, -t / 0.44, t / 0.25), 0, 1).astype("float32")
            origin = cmd.copy()
            perturbations = rng.normal(0, 0.08, (4, len(leg))).astype("float32")
            for direction in np.concatenate((perturbations, -perturbations)):
                proposal = np.clip(origin + pulse[:, None] * direction, -0.20, 0.20)
                attempt = rollout(proposal, 2)
                if score(attempt) > score(best):
                    best, cmd = attempt, proposal
            history.append(dict(round=generation + 1, center_s=center, result=best))
        paired = []
        for drive, kd in (("sdk", clamped), ("nominal", nominal)):
            sdk.kd = kd
            for ticks in range(3):
                value = rollout(cmd, ticks)
                if (drive, ticks) == ("sdk", 2) and score(value) != score(best):
                    raise ValueError("Selected action sequence did not reproduce")
                paired.append(
                    dict(damping=drive, delay_ms=20 * ticks, before=baseline[drive, 20 * ticks], after=value)
                )
    return dict(
        clip=key,
        frames=steps,
        seed=seed,
        leg_names=[sdk.names[i] for i in leg],
        history=history,
        command_delta_rad=cmd.tolist(),
        paired=paired,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "trial", "checkpoint", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args()
    if args.workers < 1 or len(args.clips) != len(set(args.clips)):
        p.error("Use positive workers and distinct motion names")
    os.environ["PM01_WORK"] = str(args.work.resolve())
    import wandb

    from pm01.paths import digest, read, write

    snapshot = read(args.trial)
    policy_sha = digest(args.checkpoint)
    if snapshot["inputs"]["checkpoint_sha256"] != policy_sha:
        raise ValueError("Frozen teacher differs from the training panel")
    accepted = {r["clip"]: r for r in snapshot["candidates"] if r["geometry"]["accepted"]}
    jobs = []
    for i, key in enumerate(sorted(args.clips)):
        record = accepted[key]
        path = args.trial.parent / (key + ".pkl")
        if record["source_pose"]["split"] != "train" or digest(path) != record["candidate_sha256"]:
            raise ValueError(f"Invalid training reference: {key}")
        cases = {
            (r["damping"], r["delay_ms"]): r
            for r in snapshot["candidate_cases"]
            if r["clip"] == key and r["start"] == "reference"
        }
        if len(cases) != 6:
            raise ValueError(f"Incomplete SDK reference starts: {key}")
        jobs.append(joblib.delayed(search)(key, joblib.load(path), args.checkpoint, cases, 20261202 + i))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group=os.getenv("PM01_GROUP"),
        name="Physical walking action search",
        mode="disabled" if args.no_wandb else "online",
        dir=str(args.out.parent),
    ) as run:
        rows = []
        for result in joblib.Parallel(n_jobs=min(args.workers, len(jobs)), return_as="generator")(jobs):
            rows.append(result)
            run.log(
                dict(clips=len(rows), completed_conditions=sum(r["after"]["completed"] for r in result["paired"]))
            )
        if digest(args.checkpoint) != policy_sha:
            raise ValueError("Frozen teacher changed during search")
        write(
            args.out,
            dict(
                trial_sha256=digest(args.trial),
                checkpoint_sha256=policy_sha,
                fitted_condition=dict(damping="sdk", delay_ms=40),
                clips=rows,
                independent_test_used=False,
                wandb=run.url,
            ),
        )
        if not args.no_wandb:
            run.save(str(args.out.resolve()), base_path=str(args.out.parent.resolve()), policy="now")


if __name__ == "__main__":
    main()
