"""Measure the SDK arm response to a virtual hand lift while the headset walks forward."""

import argparse
import json
import os
from pathlib import Path
import io

import numpy as np


def frames(count, speed, lift, axis="up"):
    from pm01.vr_input import sample_virtual

    coordinate, sign = {"up": (1, 1), "forward": (2, -1), "left": (0, -1)}[axis]
    for i in range(count):
        t = i * 0.02
        pos, quat = sample_virtual(0, 0)
        pos[:, 2] -= speed * t
        # Smoothly raise the left hand over 1.5 s, then hold for the same interval.
        fraction = np.clip((t - 2) / 1.5, 0, 1)
        pos[0, coordinate] += sign * lift * (1 - np.cos(np.pi * fraction)) / 2
        yield json.dumps(dict(frame=i, openxr_position=pos.tolist(), openxr_xyzw=quat.tolist()))


def root_velocity(rows, start_tick, end_tick):
    """Mean world XY velocity between two completed 50 Hz ticks, if available."""
    if len(rows) < end_tick:
        return None
    start, end = rows[start_tick - 1], rows[end_tick - 1]
    elapsed = end["sim_time_s"] - start["sim_time_s"]
    displacement = np.asarray(end["root_xyz"])[:2] - np.asarray(start["root_xyz"])[:2]
    return (displacement / elapsed).tolist()


def measure(args):
    import mujoco
    import wandb
    from pm01.evaluate import SDKWalk, settings
    from pm01.paths import digest, write

    sdk = SDKWalk(settings())
    d = mujoco.MjData(sdk.m)
    # The SDK models the hand end with a collision geometry on the fixed elbow-end body.
    ids = []
    for side in ("L", "R"):
        body = sdk.m.body("LINK_ELBOW_END_" + side).id
        ids.append(np.flatnonzero(sdk.m.geom_bodyid == body).item())
    table = []
    coord = {"up": 2, "forward": 0, "left": 1}[args.axis]
    for delay in args.delays:
        pair = []
        for lift in (0.0, args.distance):
            from pm01.live import play

            options = argparse.Namespace(
                **{
                    **vars(args),
                    "legs": "planner",
                    "mode": "headset",
                    "delay_ms": delay,
                    "tracker_scale": 1.0,
                    "viewer": False,
                    "realtime": False,
                }
            )
            out = io.StringIO()
            play(options, out, frames(300, args.speed, lift, args.axis))
            rows = [json.loads(line) for line in out.getvalue().splitlines()]
            positions = []
            for row in rows:
                # Use the robot root frame to exclude change in whole-body height and heading.
                d.qpos[sdk.q] = row["q"]
                mujoco.mj_forward(sdk.m, d)
                positions.append(d.geom_xpos[ids, coord].copy() - d.xpos[sdk.base, coord])
            pair.append(
                dict(
                    positions=np.asarray(positions),
                    count=len(rows),
                    upright=len(rows) == 300 and not rows[-1]["fallen"],
                    root_velocity_mps={
                        "2_to_6_s": root_velocity(rows, 100, 300),
                        "4_to_5_s": root_velocity(rows, 200, 250),
                    },
                )
            )
        ref, moved = pair
        n = min(ref["count"], moved["count"])
        response = moved["positions"][:n] - ref["positions"][:n]
        held = response[200:250]
        table.append(
            dict(
                delay_ms=delay,
                rest_ticks=ref["count"],
                lift_ticks=moved["count"],
                upright_both=ref["upright"] and moved["upright"],
                rest_world_xy_velocity_mps=ref["root_velocity_mps"],
                gesture_world_xy_velocity_mps=moved["root_velocity_mps"],
                left_displacement_m=float(held[:, 0].mean()) if len(held) == 50 else None,
                right_displacement_m=float(held[:, 1].mean()) if len(held) == 50 else None,
            )
        )
    with wandb.init(
        project=args.project,
        group=os.environ.get("PM01_GROUP"),
        name="PM01 paired virtual hand lift",
        dir=str(args.output.parent),
        mode="disabled" if args.no_wandb else "online",
    ) as run:
        write(
            args.output,
            dict(
                policy=digest(args.policy),
                adapter=digest(args.adapter),
                hands=args.hands,
                headset_speed_mps=args.speed,
                axis=args.axis,
                left_command_m=args.distance,
                scoring_interval_s=[4, 5],
                cases=table,
                wandb=run.url,
            ),
        )
        if not args.no_wandb:
            for case in table:
                for motion in ("rest", "gesture"):
                    velocity = case[f"{motion}_world_xy_velocity_mps"]["2_to_6_s"]
                    if velocity is not None:
                        run.summary[f"{motion}_{case['delay_ms']}ms/forward_mps"] = velocity[0]
            run.save(
                str(args.output.resolve()),
                base_path=str(args.output.parent.resolve()),
                policy="now",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "policy", "adapter", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--planner", type=Path)
    p.add_argument("--hands", choices=("learned", "position"), default="learned")
    p.add_argument("--axis", choices=("up", "forward", "left"), default="up")
    p.add_argument("--distance", type=float, default=0.20)
    p.add_argument("--speed", type=float, default=0.65)
    p.add_argument("--delays", type=int, nargs="+", choices=(0, 20, 40), default=[0, 20, 40])
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if not np.isfinite(a.distance) or a.distance <= 0:
        p.error("Positive finite hand displacement required")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    measure(a)


if __name__ == "__main__":
    main()
