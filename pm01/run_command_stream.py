"""Drive one PM01 simulation from 50 Hz JSON commands arriving on stdin or in a file."""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import (
    OfficialStand,
    SDKReferences,
    SDKWalk,
    settings,
    simulate,
    stand_pose,
    with_standing_start,
)
from pm01.fast_command import VariedStandingStart
from pm01.modalities import load_actor
from pm01.multimotion_audit import MotionAudit
from pm01.native_run_command import load_reference
from pm01.paths import SDK, digest, write
from pm01.run_command_series import motion, segment_scores, slowdown_bias
from pm01.run_course import calibrated
from pm01.run_stride import extend


@torch.inference_mode()
def run(a, lines):
    torch.set_num_threads(1)
    cfg = settings()
    if (
        not np.isfinite(a.seconds)
        or not 9 <= a.seconds <= 60
        or not np.isclose(a.seconds * 50, round(a.seconds * 50))
    ):
        raise ValueError("Choose a 50 Hz session length from 9 to 60 seconds")
    total = round(a.seconds * 50)
    native, _, _ = load_reference(a.reference, SDK, 9)
    stride, _ = extend(native, a.seconds)
    straight = calibrated(stride, a.calibration, a.policy, a.reference)
    signatures = dict(
        policy_sha256=digest(a.policy),
        reference_sha256=digest(a.reference),
        calibration_sha256=digest(a.calibration),
    )
    audit = MotionAudit()
    builder = SDKReferences(cfg)
    robot = load_actor(a.policy)
    neutral = stand_pose(SDKWalk(cfg).names)
    stand = OfficialStand(cfg, neutral)
    sdk = stand
    if a.seed is not None:
        sdk = VariedStandingStart(cfg, neutral)
        sdk.seed = a.seed
    if a.damping == "sdk":
        clamp = OmegaConf.load(
            SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
        ).joint_override_converter_param.damping_clamp
        sdk.kd = sdk.kd.clip(*clamp)
    updates = []
    timings = []

    def current_commands():
        return np.array(
            [
                [((updates[j + 1][0] if j + 1 < len(updates) else total) - t) / 50, speed, heading]
                for j, (t, speed, heading) in enumerate(updates)
            ]
        )

    def prepare():
        started = time.monotonic()
        commands = current_commands()
        bias = slowdown_bias(a.slowdown_calibration, signatures) if np.any(commands[:, 1] < 2.2) else 0
        planned = motion(straight, commands, total + 46, audit, bank_turn=True, slow_bias=bias)
        check = audit.check(planned)
        if not check["accepted"]:
            raise ValueError(
                f"Command at frame {updates[-1][0]} failed reference geometry: {check['rejection_reasons']}"
            )
        with tempfile.TemporaryDirectory() as tmp:
            ref = builder.build(Path(tmp), {"run": planned})["run"]
        result = with_standing_start(stand, ref, cfg.manager_env.commands.motion.body_names)
        timings.append(time.monotonic() - started)
        return result, len(result["future"]) - len(ref["future"])

    def receive(i):
        try:
            packet = json.loads(next(lines))
        except StopIteration as err:
            raise ValueError(f"Command stream ended before requested frame {i}") from err
        if packet.get("frame") != i:
            raise ValueError(f"Expected command frame {i}")
        if "speed_mps" not in packet and "course_deg" not in packet and i > 0:
            return False
        speed = packet.get("speed_mps")
        course = packet.get("course_deg")
        if (
            not isinstance(speed, (int, float))
            or isinstance(speed, bool)
            or not np.isfinite(speed)
            or (not 0 <= speed <= 2.2 if getattr(a, "rolling", False) else speed not in (0, 1.4, 2.2))
            or not isinstance(course, (int, float))
            or not np.isfinite(course)
            or abs(course) > (180 if getattr(a, "rolling", False) else 30)
            or (i == 0 and (speed, course) != (2.2, 0))
        ):
            raise ValueError(
                "Start forward at 2.2 m/s. Rolling commands accept speeds 0–2.2 m/s and courses ±180°; fixed commands accept 0/1.4/2.2 m/s and ±30°."
            )
        if updates and (speed, course) == updates[-1][1:]:
            return False
        updates.append((i, speed, course))
        return True

    receive(0)
    active, entry = prepare()

    rolling = None
    commands = current_commands()
    if getattr(a, "rolling", False):
        from pm01.rolling_run import RollingRun

        rolling = RollingRun(
            straight, audit, cfg, active, entry, slowdown_bias(a.slowdown_calibration, signatures)
        )
    command_times = []

    def step(t):
        nonlocal active, commands
        i = t - entry
        changed = i > 0 and receive(i)
        if changed:
            commands = current_commands()
        if rolling is not None and i >= 0:
            started = time.perf_counter()
            active = rolling.update(t, commands, changed)
            if changed:
                command_times.append(time.perf_counter() - started)
        elif changed:
            active, _ = prepare()
        return active

    sim = simulate(
        sdk,
        cfg,
        robot,
        active,
        max(20, a.delay_ms) // 20,
        steps=entry + total,
        record_root=True,
        reference_for_tick=step,
        measure_tick=rolling is not None,
    )
    sim.pop("velocity_xy_m_s")
    xy = np.asarray(sim.pop("root_xy_m"))
    commands = np.array(
        [
            [((updates[j + 1][0] if j + 1 < len(updates) else total) - t) / 50, v, h]
            for j, (t, v, h) in enumerate(updates)
        ]
    )
    segments = segment_scores(xy, entry, commands)
    write(
        a.output,
        dict(
            **signatures,
            updates=updates,
            rolling=rolling is not None,
            rolling_prepare_s=rolling.times if rolling is not None else [],
            command_apply_s=command_times,
            segments=segments,
            requested_s=a.seconds,
            prep_wall_s=timings,
            effective_ms=max(a.delay_ms, 20),
            damping=a.damping,
            passed=bool(sim["completed"] and all(x["passed"] for x in segments)),
            **sim,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "reference", "calibration", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--input", type=argparse.FileType("r"), default=sys.stdin)
    p.add_argument("--seconds", required=True, type=float)
    p.add_argument("--delay-ms", type=int, choices=(0, 20, 40), default=20)
    p.add_argument("--damping", choices=("nominal", "sdk"), default="sdk")
    p.add_argument(
        "--rolling", action="store_true", help="Rebuild a short forecast immediately on receipt of a new command"
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--slowdown-calibration", type=Path)
    args = p.parse_args()
    run(args, iter(args.input))
