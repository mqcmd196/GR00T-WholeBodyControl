"""Test whether the native teacher can label 50 Hz SONIC actions at zero transport delay."""

import argparse
import os
from pathlib import Path

import mujoco
import numpy as np
from pm01.native_speed import VelocityTeacher


class HeldActionTeacher(VelocityTeacher):
    def __init__(self, sdk_path, gait_path, weights, sdk):
        super().__init__(sdk_path, gait_path, weights)
        self.sdk = sdk
        self.native_order = [list(self.q).index(i) for i in sdk.q]
        if not np.array_equal(self.act[self.native_order], sdk.act) or np.any(sdk.scale == 0):
            raise ValueError("Native and SONIC action channels do not match")

    def start(self, seed, delay):
        if delay != 0:
            raise ValueError("This diagnostic isolates zero transport delay")
        self.command_ticks = 0
        self.saturated = 0
        return super().start(seed, delay)

    def advance(self, state, position, damping):
        sdk = self.sdk
        q, dq = sdk.q, sdk.dq
        if self.command_ticks % 2 == 0:
            # Match the native joint torque at the sample instant, then hold the
            # resulting SONIC position command for both native 10 ms intervals.
            torque = (self.kp * (position - state.qpos[self.q]) - damping * state.qvel[self.dq])[
                self.native_order
            ]
            target = state.qpos[q] + (torque + sdk.kd * state.qvel[dq]) / sdk.kp
            action = (target - sdk.offset) / sdk.scale
            self.saturated += int(np.any(np.abs(action) > 20))
            self.held = sdk.offset + sdk.scale * action.clip(-20, 20)
        self.command_ticks += 1
        lo, hi = self.model.actuator_ctrlrange[sdk.act].T
        for _ in range(5):
            torque = sdk.kp * (self.held - state.qpos[q]) - sdk.kd * state.qvel[dq]
            state.ctrl[sdk.act] = torque.clip(lo, hi)
            mujoco.mj_step(self.model, state)
        mujoco.mj_forward(self.model, state)


def main():
    import wandb

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "gait", "teacher", "bank", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    from pm01.evaluate import SDKWalk, settings
    from pm01.paths import SDK, digest, read, write

    bank = read(args.bank / "bank.json")
    weights = args.teacher / "selected.npy"
    if digest(weights) != bank["teacher"]:
        raise ValueError("Native speed teacher differs from the reference bank")
    sdk = SDKWalk(settings())
    native = VelocityTeacher(SDK, args.gait, weights)
    held = HeldActionTeacher(SDK, args.gait, weights, sdk)
    nominal = sdk.kd.copy()
    rows = [r for r in bank["cases"].values() if r["split"] == "train" and r["delay_ms"] == 0]
    seeds = sorted({r["seed"] for r in rows})[:2]
    results = []
    for row in sorted(rows, key=lambda r: (r["seed"], r["damping"])):
        if row["seed"] not in seeds:
            continue
        profile = row["damping"]
        sdk.kd = nominal if profile == "nominal" else nominal.clip(*native.clamp)
        condition = row["seed"], 0, profile, True, 1.3, 0.12
        control = native.measure(condition, compensate=True)
        if control["fast"] != row["native"]["fast"] or not np.isclose(
            control["median_mps"], row["native"]["median_mps"], rtol=0, atol=1e-6
        ):
            raise ValueError("Could not reproduce the 100 Hz teacher control")
        result = held.measure(condition, compensate=True)
        results.append(
            dict(
                seed=row["seed"],
                damping=profile,
                native_100hz=control,
                native_with_sonic_actions_50hz=result,
                clipped_targets=held.saturated,
            )
        )
    if len(results) != 4:
        raise ValueError("Expected two training starts and both damping profiles")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=args.project,
        group=os.getenv("PM01_GROUP"),
        name="Native speed teacher with 50 Hz SONIC commands",
        dir=str(args.out.parent),
        mode="disabled" if args.no_wandb else "online",
    ) as wb:
        counts = {
            name: sum(row[name]["fast"] for row in results)
            for name in ("native_100hz", "native_with_sonic_actions_50hz")
        }
        write(
            args.out,
            dict(
                teacher=bank["teacher"], split="train", scores=counts, cases=results, wandb=wb.url
            ),
        )
        if not args.no_wandb:
            wb.summary.update(counts)
            wb.save(str(args.out.resolve()), base_path=str(args.out.parent.resolve()), policy="now")


if __name__ == "__main__":
    main()
