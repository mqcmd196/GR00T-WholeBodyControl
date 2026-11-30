"""Score a forward run, a two-second braking command, and a stationary hold in the EDU SDK."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


def score(positions, completed, *, run_ticks=(150, 450), hold_ticks=(600, 700), heading=(1.0, 0.0)):
    """Use consecutive 50 Hz physical root positions for both independent plants."""
    xy = np.asarray(positions)
    velocity = 50 * np.diff(xy, axis=0)
    run = velocity[slice(*run_ticks)] @ heading
    start, end = hold_ticks
    hold = velocity[start:end]
    median = p10 = hold_mean = hold_excursion = None
    if len(run) == run_ticks[1] - run_ticks[0]:
        p10, median = np.quantile(run, [0.1, 0.5]).tolist()
    if len(hold) == end - start:
        hold_mean = float(np.linalg.norm(hold, axis=1).mean())
        hold_excursion = float(np.linalg.norm(xy[start : end + 1] - xy[start], axis=1).max())
    fast = median is not None and median >= 2 and p10 >= 1.7
    stopped = bool(
        completed and hold_mean is not None and hold_mean <= 0.15 and hold_excursion <= 0.20
    )
    return dict(
        completed=completed,
        median_mps=median,
        p10_mps=p10,
        hold_mean_speed_mps=hold_mean,
        hold_max_excursion_m=hold_excursion,
        fast=fast,
        stopped=stopped,
        fast_and_stopped=bool(fast and stopped),
    )


def commanded_reference(teacher, seed, hold):
    gait = teacher.start(seed, 20)
    poses = [gait.data.qpos.copy()]
    damping = teacher.kd.clip(*teacher.clamp)
    stop_xy = None
    loaded_target = None
    hold_tick = None
    for tick in range(1490):
        # Preserve the validated acceleration and running command until t = 9 s.
        fraction = np.clip((tick - 900) / 200, 0, 1)
        remaining = float(1 - fraction**2 * (3 - 2 * fraction))
        forward = None if tick < 900 else 2.2 * remaining
        lateral = None
        if hold == "position" and tick >= 1100:
            state = gait.data
            if stop_xy is None:
                stop_xy = state.qpos[:2].copy()
            velocity = 2 * (stop_xy - state.qpos[:2]) - 0.3 * state.qvel[:2]
            yaw = np.arctan2(state.xmat[teacher.base, 3], state.xmat[teacher.base, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            command = np.array([[c, s], [-s, c]]) @ velocity
            forward, lateral = command.clip(-0.35, 0.35)
        if hold == "supported" and tick >= 1100 and loaded_target is None:
            if np.linalg.norm(gait.data.qvel[:2]) <= 0.20 and teacher.support(gait.data) == set(
                teacher.foot_bodies
            ):
                loaded_target = gait.queue[-1].copy()
                hold_tick = tick
        if loaded_target is None:
            teacher.step(
                gait,
                tick,
                damping,
                True,
                1.3,
                0.12,
                True,
                target_speed=forward,
                lateral_speed=lateral,
                residual_scale=remaining,
            )
        else:
            gait.queue.append(loaded_target)
            teacher.advance(gait.data, gait.queue.popleft(), damping)
        state = gait.data
        if not np.isfinite(state.qpos).all():
            raise FloatingPointError("Nonfinite native gait state")
        if state.qpos[2] < 0.48 or state.xmat[teacher.base, 8] < 0.7:
            return np.asarray(poses), tick + 1, hold_tick
        if tick % 2:
            poses.append(state.qpos.copy())
    return np.asarray(poses), None, hold_tick


def run(args):
    from omegaconf import OmegaConf
    import wandb

    from pm01 import native_references, native_speed
    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.modalities import load_actor
    from pm01.paths import SDK, digest, read, write

    torch.set_num_threads(1)
    weights = args.teacher / "selected.npy"
    info = read(args.teacher / "complete.json")
    if not info["eligible"] or digest(weights) != info["selected_sha256"]:
        raise ValueError("Expected the validated native speed teacher")
    native_references.initialize(SDK, args.gait, weights)
    cfg = settings()
    sdk = SDKWalk(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    actor = load_actor(args.policy)
    starts = {
        "train": range(201000, 201002),
        "validation": range(211000, 211002),
        "validation-extra": range(231000, 231008),
    }
    seeds = starts[args.split]
    source, results = {}, []
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.inference_mode(),
        wandb.init(
            project=args.project,
            group=os.environ.get("PM01_GROUP"),
            name=f"PM01 run and stop {args.hold} {args.split}",
            dir=str(args.out.parent),
            mode="disabled" if args.no_wandb else "online",
        ) as wb,
    ):
        for seed in seeds:
            poses, failed_tick, hold_tick = commanded_reference(
                native_speed.teacher, seed, args.hold
            )
            key = f"run-stop-{seed}"
            data = score(poses[:701, :2], len(poses) >= 701)
            source[key] = dict(native=data, frames=len(poses), failed_at_100hz_tick=failed_tick)
            if args.hold == "supported":
                source[key]["held_target_at_100hz_tick"] = hold_tick
            if len(poses) != 746:
                continue
            item, conversion = native_references.convert(poses, native_speed.teacher.model, True)
            geometry = native_references.audit.check(item)
            source[key].update(geometry=geometry, conversion=conversion)
            if not geometry["accepted"]:
                continue
            ref = build_references(cfg, Path(tmp), {key: item})[key]
            if len(ref["future"]) < 745:
                raise ValueError("Missing commanded continuation after the scoring interval")
            for profile, gain in (("nominal", nominal), ("sdk", nominal.clip(*clamp))):
                sdk.kd = gain
                for delay in (0, 20, 40):
                    sim = simulate(sdk, cfg, actor, ref, delay // 20, steps=700, record_root=True)
                    metrics = score(sim["root_xy_m"], sim["completed"])
                    results.append(
                        dict(
                            seed=seed,
                            damping=profile,
                            delay_ms=delay,
                            **metrics,
                            survival_s=sim["survival_s"],
                            first_failure=sim["first_failure"],
                        )
                    )
        counts = dict(
            expected=6 * len(seeds),
            evaluated=len(results),
            completed=sum(r["completed"] for r in results),
            stopped=sum(r["stopped"] for r in results),
            fast_and_stopped=sum(r["fast_and_stopped"] for r in results),
        )
        write(
            args.out,
            dict(
                split=args.split,
                hold=args.hold,
                native_delay_ms=20,
                native_damping="sdk",
                teacher=digest(weights),
                policy=digest(args.policy),
                source=source,
                cases=results,
                summary=counts,
                brake_interval_s=[9, 11],
                stop_interval_s=[12, 14],
                speed_interval_s=[3, 9],
                hold_mean_speed_limit_mps=0.15,
                hold_excursion_limit_m=0.20,
                wandb=wb.url,
            ),
        )
        if not args.no_wandb:
            wb.summary.update(counts)
            wb.save(str(args.out.resolve()), base_path=str(args.out.parent.resolve()), policy="now")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "teacher", "gait", "policy", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--sdk", type=Path, help="Override the serial SDK in the prepared work directory"
    )
    p.add_argument("--split", choices=("train", "validation", "validation-extra"), default="train")
    p.add_argument(
        "--hold",
        choices=("zero-speed", "position", "supported"),
        default="zero-speed",
        help="After braking, command zero speed, use position feedback, or hold joint targets at double support",
    )
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    if args.sdk:
        os.environ["PM01_SDK"] = str(args.sdk.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
