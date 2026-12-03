"""Compare two gradual turns with straight running from the same official standing start."""

import argparse
from pathlib import Path
import tempfile

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation, Slerp
import torch

from pm01.evaluate import (
    OfficialStand,
    SDKWalk,
    build_references,
    settings,
    simulate,
    stand_pose,
    with_standing_start,
)
from pm01.fast_command import VariedStandingStart
from pm01.modalities import load_actor
from pm01.multimotion_audit import MotionAudit
from pm01.native_run_command import load_reference
from pm01.paths import SDK, digest, read, write
from pm01.run_course import calibrated, rotate_trajectory
from pm01.run_steering import turn_angles
from pm01.run_stride import extend


def window(velocity, start, end, degrees):
    values = velocity[start:end]
    if len(values) != end - start:
        return None
    vx, vy = values.mean(axis=0)
    heading = np.degrees(np.arctan2(vy, vx))
    target = np.deg2rad(degrees)
    error = (heading - degrees + 180) % 360 - 180
    return dict(
        heading_deg=float(heading),
        error_deg=float(error),
        forward_mps=float(vx * np.cos(target) + vy * np.sin(target)),
    )


def slower_stride(item, fraction, target_mps):
    """Change the phase rate of the running gait while retaining consistent poses and XY travel."""
    rate = 1.0 + (target_mps / 2.2 - 1.0) * fraction
    frames = np.r_[0.0, np.cumsum((rate[:-1] + rate[1:]) / 2)]
    source = np.arange(len(rate))
    result = dict(item)
    for name in ("root_trans_offset", "dof", "pose_aa"):
        values = item[name]
        flat = values.reshape(len(values), -1)
        sampled = np.column_stack([np.interp(frames, source, col) for col in flat.T])
        result[name] = sampled.reshape(values.shape).astype(values.dtype)
    rotations = Rotation.from_quat(item["root_rot"], scalar_first=True)
    orientation = Slerp(source, rotations)(frames)
    result["root_rot"] = orientation.as_quat(scalar_first=True).astype(item["root_rot"].dtype)
    result["pose_aa"][:, 0] = orientation.as_rotvec()
    return result


def run(args):
    torch.set_num_threads(1)
    cfg = settings()
    native, _, _ = load_reference(args.reference, SDK, 9)
    extended, _ = extend(native, 12)
    straight = calibrated(extended, args.calibration, args.policy, args.reference)
    fraction = turn_angles(len(straight["dof"]), 5, 1.0)
    actor = load_actor(args.policy)
    stand = stand_pose(SDKWalk(cfg).names)
    reference_start = OfficialStand(cfg, stand)
    sdk = VariedStandingStart(cfg, stand)
    sdk.seed = args.seed
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    audit = MotionAudit()
    rows = []
    results = dict(
        policy_sha256=digest(args.policy),
        reference_sha256=digest(args.reference),
        calibration_sha256=digest(args.calibration),
        seed=args.seed,
        cases=rows,
    )
    commands = [(0, 1.4, 0.0)] if args.slowdown else [(a, 2.2, 0.0) for a in (0, 30, -30)]
    if args.slowdown_calibration:
        sample = read(args.slowdown_calibration)
        if (
            not args.slowdown
            or sample["seed"] == args.seed
            or len(sample["cases"]) != 6
            or any(sample[k] != results[k] for k in ("policy_sha256", "reference_sha256", "calibration_sha256"))
        ):
            raise ValueError("Use an uncorrected slowdown report from this package and a separate physical seed")
        cases = sample["cases"]
        if not all(
            r["command_mps"] == 1.4
            and not r.get("bias_deg")
            and r["completed"]
            and r["command_deg"] == 0
            and r["after"] is not None
            for r in cases
        ):
            raise ValueError("Calibration requires six complete uncorrected straight slowdown trials")
        headings = {(r["damping"], r["effective_ms"]): r["after"]["heading_deg"] for r in cases}
        if set(headings) != {(kd, ms) for kd in ("nominal", "sdk") for ms in (20, 40)}:
            raise ValueError("Missing drive or delay in speed calibration")
        bias = -float(np.median(list(headings.values())))
        commands.append((0, 1.4, bias))
        results["slowdown_calibration_sha256"] = digest(args.slowdown_calibration)
    for degrees, speed, bias in commands:
        motion = straight if degrees == 0 else rotate_trajectory(straight, np.deg2rad(degrees) * fraction)
        if args.slowdown:
            motion = slower_stride(straight, fraction, speed)
            if bias:
                motion = rotate_trajectory(motion, np.deg2rad(bias) * fraction)
        geometry = audit.check(motion)
        if not geometry["accepted"]:
            results["rejected_geometry"] = geometry
            for damping in ("nominal", "sdk"):
                for delay in (0, 20, 40):
                    rows.append(
                        dict(
                            command_deg=degrees,
                            command_mps=speed,
                            bias_deg=bias,
                            damping=damping,
                            delay_ms=delay,
                            completed=False,
                            passed=False,
                            outcome="reference_rejected",
                        )
                    )
            continue
        with tempfile.TemporaryDirectory() as tmp:
            ref = build_references(cfg, Path(tmp), {"run": motion})["run"]
        joined = with_standing_start(reference_start, ref, cfg.manager_env.commands.motion.body_names)
        entry = len(joined["future"]) - len(ref["future"])
        for damping, kd in (("nominal", nominal), ("sdk", nominal.clip(*clamp))):
            sdk.kd = kd
            for delay in (0, 20, 40):
                effective = max(20, delay)
                sim = simulate(sdk, cfg, actor, joined, effective // 20, steps=entry + 600)
                velocity = np.asarray(sim.pop("velocity_xy_m_s"))[entry:]
                before = window(velocity, 150, 250, 0)
                after = window(velocity, 450, 600, degrees)
                passed = False
                if sim["completed"] and before is not None and after is not None:
                    final_speed_ok = (
                        abs(after["forward_mps"] - speed) <= 0.2 if args.slowdown else after["forward_mps"] >= 1.9
                    )
                    passed = (
                        final_speed_ok
                        and before["forward_mps"] >= 1.9
                        and max(abs(before["error_deg"]), abs(after["error_deg"])) <= 10
                    )
                rows.append(
                    dict(
                        command_deg=degrees,
                        command_mps=speed,
                        bias_deg=bias,
                        damping=damping,
                        delay_ms=delay,
                        effective_ms=effective,
                        before=before,
                        after=after,
                        passed=bool(passed),
                        **sim,
                    )
                )
        write(args.output.with_suffix(".partial.json"), results)
    write(args.output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("policy", "reference", "calibration", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--slowdown", action="store_true", help="Test 2.2 to 1.4 m/s at fixed heading instead of the turn panel"
    )
    parser.add_argument(
        "--slowdown-calibration",
        type=Path,
        help="Compare the uncorrected slowdown with the bias fitted on a separate standing seed",
    )
    with torch.inference_mode():
        run(parser.parse_args())
