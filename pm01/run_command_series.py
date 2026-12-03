"""Apply a series of speed and heading changes without resetting the simulated PM01."""

import argparse
from pathlib import Path
import tempfile

import mujoco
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
from pm01.run_stride import extend

# From six uncorrected straight slowdown rollouts on a separate calibration start.
SLOW_BIAS = np.deg2rad(-12.015663940356468)


def slowdown_bias(report, signatures):
    if report is None:
        validated = (
            "1bacdd08f0baad617d2c867c4ff9a4485afd451ec1431ff07aa90a3f14126a5c",
            "97a3d451993df799b3f730c97fb4e70e783a825b722e118fb6edc64f74b3a611",
            "74833f1a42d394628de890dcb2d0ef638e1a4c60a5189a7f4f6811bdf1eb14a2",
        )
        if (
            tuple(signatures[key] for key in ("policy_sha256", "reference_sha256", "calibration_sha256"))
            != validated
        ):
            raise ValueError("A new controller/reference requires its training slowdown calibration report")
        return SLOW_BIAS
    data = read(report)
    if any(data[k] != v for k, v in signatures.items()):
        raise ValueError("Slowdown calibration does not match this controller, reference and course")
    cases = data["cases"]
    if len(cases) != 6 or not all(
        r["command_mps"] == 1.4
        and r["command_deg"] == 0
        and not r.get("bias_deg")
        and r["completed"]
        and r["after"] is not None
        for r in cases
    ):
        raise ValueError("Expected six complete uncorrected straight slowdowns")
    values = {(r["damping"], r["effective_ms"]): r["after"]["heading_deg"] for r in cases}
    if (
        set(values) != {(d, m) for d in ("nominal", "sdk") for m in (20, 40)}
        or not np.isfinite(list(values.values())).all()
    ):
        raise ValueError("Incomplete damping/delay calibration")
    return -np.deg2rad(np.median(list(values.values())))


def validate(commands):
    c = np.asarray(commands, dtype=float)
    if c.ndim != 2 or c.shape[1] != 3 or not len(c) or not np.isfinite(c).all():
        raise ValueError("Supply a duration, speed and course in degrees for each command")
    if (
        not np.isin(c[:, 1], [0, 1.4, 2.2]).all()
        or (abs(c[:, 2]) > 30).any()
        or not np.allclose(c[:, 0] * 50, np.rint(c[:, 0] * 50), rtol=0)
        or (c[:, 0] < 4).any()
        or not 9 <= c[:, 0].sum() <= 60
        or tuple(c[0, 1:]) != (2.2, 0)
    ):
        raise ValueError(
            "Begin at 2.2 m/s forward; use 4 s or longer on the 50 Hz grid, 0/1.4/2.2 m/s, ±30°, 9–60 s total"
        )
    return c


def motion(source, commands, n, audit, *, limit_turn=True, bank_turn=False, slow_bias=SLOW_BIAS, start_frame=0):
    # Each prefix holds the last received target. No time or value of a subsequent command is required.
    onset = np.r_[0, np.rint(np.cumsum(commands[:-1, 0]) * 50).astype(int)]
    t = np.arange(n)
    speed = np.full(n, 2.2)
    turn = np.zeros(n)
    for start, (_, v, deg) in zip(onset[1:], commands[1:], strict=True):
        if start >= n:
            break
        alpha = np.clip((t[start:] - start) / 150, 0, 1)
        alpha *= alpha * (3 - 2 * alpha)
        speed[start:] = speed[start] * (1 - alpha) + v * alpha
        angle = np.angle(np.exp(1j * (np.deg2rad(deg) - turn[start])))
        # The validated 30-degree turn over 3 s peaks at 15 degrees/s.
        # Cap larger course changes at that yaw rate, using only the incoming target.
        ramp = max(150, abs(np.rad2deg(angle)) * 5) if limit_turn else 150
        u = np.clip((t[start:] - start) / ramp, 0, 1)
        turn[start:] = turn[start] + angle * u * u * (3 - 2 * u)
    phase = np.r_[0, np.cumsum((speed[1:] + speed[:-1]) / (2 * 2.2))]
    # At a stopped-to-moving transition use the source's original push-off, measured from rest.
    restart = [
        start
        for j, start in enumerate(onset)
        if j and start < n and speed[start] < 1e-6 and commands[j - 1, 1] == 0 and commands[j, 1] > 0
    ]
    local_phase = phase.copy()
    for start in restart:
        if start < n:
            local_phase[start:] = phase[start:] - phase[start]
    axis = np.arange(len(source["dof"]))
    if np.max(local_phase) >= len(axis):
        raise ValueError("Insufficient source horizon")

    if not 0 <= start_frame < n:
        raise ValueError("Invalid forecast origin")
    # A rolling control window needs only relative XY displacements. Re-anchor each
    # slice locally, retaining the true stride phase and turn derivative at its start.
    previous_turn = turn[max(0, start_frame - 1)]
    local_phase = local_phase[start_frame:]
    turn = turn[start_frame:]
    speed = speed[start_frame:]
    restart = [s - start_frame for s in restart if s > start_frame]

    def interp(a):
        return np.stack([np.interp(local_phase, axis, col) for col in a.T], axis=1)

    q = interp(source["dof"])
    root = interp(source["root_trans_offset"])
    # Preserve position across restarts, but use new local displacements after each start.
    for start in restart:
        if 0 < start < n:
            root[start:, :2] += root[start - 1, :2] - root[start, :2]
    lo = max(0, min(len(axis) - 2, int(np.floor(local_phase.min()))))
    hi = max(lo + 2, min(len(axis), int(np.ceil(local_phase.max())) + 1))
    orientation = Slerp(axis[lo:hi], Rotation.from_quat(source["root_rot"][lo:hi], scalar_first=True))(local_phase)
    weight = np.clip(speed / 1.4, 0, 1)
    moving = weight < 1
    if moving.any():
        q[moving] = q[moving] * weight[moving, None] + source["dof"][0] * (1 - weight[moving, None])
        # Interpolate only pitch and roll towards the standing launch posture, preserving course.
        initial = Rotation.from_quat(source["root_rot"][0], scalar_first=True)
        rel = initial.inv() * orientation[moving]
        quat = orientation.as_quat()
        quat[moving] = (initial * Rotation.from_rotvec(rel.as_rotvec() * weight[moving, None])).as_quat()
        orientation = Rotation.from_quat(quat)
        poses = np.column_stack([root[moving], orientation[moving].as_quat(scalar_first=True), q[moving]])
        gap = audit.floor_heights(poses).min(axis=1)
        root[moving, 2] -= np.where(gap > 0, gap * (1 - weight[moving]), gap)
    pose = np.concatenate([orientation.as_rotvec()[:, None], q[:, :, None] * audit.model.jnt_axis[1:]], axis=1)
    item = dict(
        fps=50,
        root_trans_offset=root.astype("f"),
        root_rot=orientation.as_quat(scalar_first=True).astype("f"),
        dof=q.astype("f"),
        pose_aa=pose.astype("f"),
    )
    # At a hold, keep the last slow-course compensation.
    bias = np.clip((2.2 - speed) / 0.8, 0, 1) * slow_bias
    turned = rotate_trajectory(item, turn + bias)
    if bank_turn:
        # A curved path needs inward acceleration. Tilt around the ground projection
        # and clear the actual sole mesh at stance; preserve the source airborne gap.
        yaw_rate = np.diff(turn, prepend=previous_turn) * 50
        bank = -np.arctan2(speed * yaw_rate, 9.81)
        ids = np.flatnonzero(np.abs(bank) > 1e-8)
        if len(ids):
            heading = turn[ids]
            axes = np.column_stack([np.cos(heading), np.sin(heading), np.zeros(len(ids))])
            root = turned["root_trans_offset"]
            quat = turned["root_rot"]
            rotation = Rotation.from_rotvec(axes * bank[ids, None])
            new = rotation * Rotation.from_quat(quat[ids], scalar_first=True)
            shifted = rotation.apply(np.column_stack([np.zeros((len(ids), 2)), root[ids, 2]]))
            old = audit.floor_heights(np.column_stack([root[ids], quat[ids], q[ids]])).min(axis=1)
            root[ids, :2] += shifted[:, :2]
            quat[ids] = new.as_quat(scalar_first=True)
            bottom = audit.floor_heights(np.column_stack([root[ids], quat[ids], q[ids]])).min(axis=1)
            root[ids, 2] += old - bottom
            turned["pose_aa"][ids, 0] = new.as_rotvec()
    return turned


class CommandedSDK(VariedStandingStart):
    def init(self, ref):
        if self.seed is None:
            return OfficialStand.init(self, ref)
        return super().init(ref)

    def observations(self, d, ref, t, previous, hist):
        active = np.searchsorted(self.starts, t, side="right") - 1
        forecast = self.forecasts[active]
        tick = min(t + self.reference_lead, len(forecast["future"]) - 1)
        return super().observations(d, forecast, tick, previous, hist)


def segment_scores(xy, entry, commands):
    start = entry
    rows = []
    for duration, speed, heading in commands:
        end = start + round(duration * 50)
        sample = xy[end - 100 : end + 1]
        metrics = dict(speed_mps=None, heading_error_deg=None, excursion_m=None)
        ok = False
        if end - start >= 100 and len(sample) == 101:
            v = np.diff(sample, axis=0) * 50
            if speed:
                vx, vy = v.mean(axis=0)
                rad = np.deg2rad(heading)
                projected = float(vx * np.cos(rad) + vy * np.sin(rad))
                error = float((np.rad2deg(np.arctan2(vy, vx)) - heading + 180) % 360 - 180)
                ok = abs(projected - speed) <= 0.30 and abs(error) <= 12
                metrics.update(speed_mps=projected, heading_error_deg=error)
            else:
                vel = float(np.linalg.norm(v, axis=1).mean())
                excursion = float(np.linalg.norm(sample - sample[0], axis=1).max())
                ok = vel <= 0.15 and excursion <= 0.20
                metrics.update(speed_mps=vel, excursion_m=excursion)
        rows.append(
            dict(
                duration_s=float(duration),
                command_mps=float(speed),
                course_deg=float(heading),
                passed=bool(ok),
                **metrics,
            )
        )
        start = end
    return rows


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    commands = validate(a.command)
    cfg = settings()
    actor = load_actor(a.policy)
    native, _, _ = load_reference(a.reference, SDK, 9)
    duration = float(commands[:, 0].sum())
    extended, _ = extend(native, duration)
    straight = calibrated(extended, a.calibration, a.policy, a.reference)
    stand = stand_pose(SDKWalk(cfg).names)
    sdk = CommandedSDK(cfg, stand)
    start = OfficialStand(cfg, stand)
    audit = MotionAudit()
    starts = np.r_[0, np.rint(np.cumsum(commands[:-1, 0]) * 50).astype(int)]
    limits = np.r_[starts[1:], round(duration * 50)]
    packed = {}
    checks = []
    signature = dict(
        policy_sha256=digest(a.policy),
        reference_sha256=digest(a.reference),
        calibration_sha256=digest(a.calibration),
    )
    bias = (
        slowdown_bias(getattr(a, "slowdown_calibration", None), signature) if np.any(commands[:, 1] < 2.2) else 0.0
    )
    results = dict(
        **signature,
        slowdown_bias_rad=float(bias),
        bank_turn=a.bank_turn,
        compensate_delay=a.compensate_delay,
        limit_turn=not a.fixed_turn_time,
        commands=commands.tolist(),
        geometry=checks,
        seed=a.seed,
        cases=[],
        independent_test_used=False,
    )
    for j, limit in enumerate(limits):
        item = motion(
            straight,
            commands[: j + 1],
            limit + 46,
            audit,
            limit_turn=not a.fixed_turn_time,
            bank_turn=a.bank_turn,
            slow_bias=bias,
        )
        quality = audit.check(item)
        checks.append(quality)
        if not quality["accepted"]:
            results.update(status="reference_rejected", prefix=j + 1)
            write(a.output, results)
            return
        packed[str(j)] = item
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), packed)
    sdk.forecasts = [
        with_standing_start(start, refs[str(i)], cfg.manager_env.commands.motion.body_names)
        for i in range(len(commands))
    ]
    entry = len(sdk.forecasts[0]["future"]) - len(refs["0"]["future"])
    sdk.starts = np.r_[0, entry + starts[1:]]
    full = sdk.forecasts[-1]
    for i, prev in enumerate(sdk.forecasts[:-1]):
        end = int(entry + limits[i])
        for key in ("root_pos_w", "root_quat_w", "dof_pos"):
            np.testing.assert_allclose(full[key][:end], prev[key][:end], atol=2e-5)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.seed = a.seed
    for label, kd in (("nominal", nominal), ("sdk", nominal.clip(*clamp))):
        sdk.kd = kd
        for delay in (0, 20, 40):
            effective = max(delay, 20)
            # The first 20 ms is part of the calibrated gait. Anticipate only extra queued ticks.
            sdk.reference_lead = (effective - 20) // 20 if a.compensate_delay else 0
            sim = simulate(
                sdk, cfg, actor, full, effective // 20, steps=entry + round(duration * 50), record_root=True
            )
            segments = segment_scores(np.asarray(sim.pop("root_xy_m")), entry, commands)
            sim.pop("velocity_xy_m_s")
            results["cases"].append(
                dict(
                    damping=label,
                    delay_ms=delay,
                    effective_ms=effective,
                    segments=segments,
                    passed=bool(sim["completed"] and all(s["passed"] for s in segments)),
                    **sim,
                )
            )
            write(a.output.with_suffix(".partial.json"), results)
    results["status"] = "evaluated"
    write(a.output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "reference", "calibration", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--slowdown-calibration",
        type=Path,
        help="Six uncorrected training slowdowns for a different calibrated package",
    )
    p.add_argument(
        "--bank-turn", action="store_true", help="Add the lean required by commanded centripetal acceleration"
    )
    p.add_argument(
        "--compensate-delay",
        action="store_true",
        help="Forecast additional queued ticks using only the latest command",
    )
    p.add_argument(
        "--fixed-turn-time", action="store_true", help="Reproduce the three-second course change control"
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--command",
        type=float,
        nargs=3,
        metavar=("DURATION_S", "MPS", "COURSE_DEG"),
        action="append",
        required=True,
    )
    run(p.parse_args())
