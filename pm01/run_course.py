"""Steer the SONIC running reference from measured cross-track position and velocity."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch


class RunCourse:
    def __init__(self, actor, entry):
        self.actor = actor
        self.entry = entry

    def at(self, obs, ref, t, data, sdk):
        if t == 0:
            self.origin = data.qpos[:2].copy()
            self.turn = 0.0
        if t <= self.entry:
            self.origin = data.qpos[:2].copy()
        elapsed = (t - self.entry) / 50
        ramp = np.clip((elapsed - 1) / 2, 0, 1)
        lateral = data.qpos[1] - self.origin[1]
        angle = np.arctan2(-0.30 * lateral - 0.80 * data.qvel[1], 2.2)
        target = ramp * np.clip(angle, -np.deg2rad(22), np.deg2rad(22))
        self.turn += 0.10 * (target - self.turn)
        token = obs["tokenizer"].clone()
        rot = Rotation.from_quat(data.xquat[sdk.base], scalar_first=True)
        turn = rot.inv() * Rotation.from_euler("z", self.turn) * rot
        axes = token[..., 481:541].reshape(10, 3, 2)
        axes.copy_(torch.from_numpy(turn.as_matrix()).to(axes) @ axes)
        return self.actor({**obs, "tokenizer": token})


def _check_course_panel(report, *, seed=None, correction=None):
    """Keep the six requested trials distinct even when 0 and 20 ms use the same buffer."""
    expected = {(gain, ms, max(ms, 20)) for gain in ("nominal", "sdk") for ms in (0, 20, 40)}
    trials = {(r["damping"], r["delay_ms"], r["effective_delay_ms"]) for r in report["cases"]}
    if (
        len(report["cases"]) != len(expected)
        or trials != expected
        or report["standing_perturbation_seed"] != seed
        or report["course_calibration_sha256"] != correction
        or report["controller"] != "SONIC"
        or report["running_seconds"] != 30
        or report.get("track_course")
        or not report.get("repeated_stride")
        or report["start"] != "official_stand"
        or report["commands"] != [[30.0, 2.2, 0.0, 0.0]]
    ):
        raise ValueError("Mismatched 30 s course trials, start or calibration")


def calibration(report):
    """Fit one heading bias for this controller and packed reference on training rollouts."""
    _check_course_panel(report)
    cases = report["cases"]
    if not all(c["completed"] and c["sustained_2mps"] for c in cases):
        raise ValueError("Expected the unsteered 30 s six-condition training calibration")
    xy = np.asarray([c["command_displacement_xy_m"] for c in cases])
    if not np.isfinite(xy).all() or np.any(xy[:, 0] <= 0):
        raise ValueError("Invalid forward displacement in calibration")
    return dict(
        format="pm01-run-course-v1",
        controller=report["policy_sha256"],
        packed_reference=report["packed_reference_sha256"],
        correction_rad=float(np.median(-np.arctan2(xy[:, 1], xy[:, 0]))),
    )


def orient_course(item, correction):
    """Turn the planned motion into its calibrated course in world coordinates before scoring."""
    if not np.isfinite(correction) or abs(correction) > np.pi / 2:
        raise ValueError("Invalid course calibration")
    t = np.minimum(np.arange(len(item["dof"])) / 100.0, 1.0)
    angles = correction * t**2 * (3 - 2 * t)
    return rotate_trajectory(item, angles)


def rotate_trajectory(item, angles):
    """Apply world yaw to each pose and rotate each displacement about its local path."""
    rotation = Rotation.from_euler("z", angles)
    pos = item["root_trans_offset"].copy()
    delta = np.diff(pos, axis=0)
    mid = Rotation.from_euler("z", (angles[:-1] + angles[1:]) / 2)
    pos[1:, :2] = pos[0, :2] + mid.apply(delta)[:, :2].cumsum(0)
    orientation = rotation * Rotation.from_quat(item["root_rot"], scalar_first=True)
    pose = item["pose_aa"].copy()
    pose[:, 0] = orientation.as_rotvec()
    return {
        **item,
        "root_trans_offset": pos,
        "root_rot": orientation.as_quat(scalar_first=True).astype("f"),
        "pose_aa": pose,
    }


def calibrated(item, path, policy, packed):
    from pm01.paths import digest, read

    c = read(path)
    if (
        c["format"] != "pm01-run-course-v1"
        or c["controller"] != digest(policy)
        or c["packed_reference"] != digest(packed)
    ):
        raise ValueError("Course calibration is for a different controller or command")
    return orient_course(item, c["correction_rad"])


def prepare_course(work, policy, packed, output):
    """Calibrate on the standard stand, then check four independent physical starts."""
    from pathlib import Path
    import subprocess
    import sys
    from pm01.paths import digest, read, write

    audit_dir = output.parent / ("course-audit-" + digest(policy)[:12] + "-" + digest(packed)[:12])
    audit_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "pm01.sim",
        "--mode",
        "planner",
        "--work",
        str(work),
        "--policy",
        str(policy),
        "--run-reference",
        str(packed),
        "--official-run-start",
        "--repeat-stride",
        "--command",
        "30",
        "2.2",
        "0",
        "0",
    ]
    signature = {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in ("sim", "run_stride", "run_course", "fast_command", "evaluate", "plant")
    }
    signature.update(controller=digest(policy), reference=digest(packed))
    done = audit_dir / "decision.json"

    def check_output(accepted):
        if not accepted and output.exists():
            raise ValueError(f"Rejected course has a stale calibration at {output}. Use a fresh destination.")

    def check_report(report, **settings):
        _check_course_panel(report, **settings)
        if (report["policy_sha256"], report["packed_reference_sha256"]) != (
            signature["controller"], signature["reference"]
        ):
            raise ValueError("Course results belong to another controller or reference")

    if done.exists():
        saved = read(done)
        if saved.get("signature") == signature:
            check_output(saved["accepted"])
            if not saved["accepted"] or (
                output.exists() and digest(output) == saved["calibration_sha256"]
            ):
                return
    if output.exists():
        prior = read(output)
        if (
            prior.get("format") != "pm01-run-course-v1"
            or prior.get("controller") != signature["controller"]
            or prior.get("packed_reference") != signature["reference"]
        ):
            raise ValueError(f"Unrecognized or mismatched course calibration at {output}")
    baseline = audit_dir / "baseline.json"
    subprocess.run([*command, "--output", str(baseline)], check=True)
    report = read(baseline)
    check_report(report)
    if not all(r["completed"] and r["sustained_2mps"] for r in report["cases"]):
        write(done, dict(signature=signature, accepted=False, stage="baseline"))
        check_output(False)
        return
    fit = audit_dir / "candidate.json"
    write(fit, calibration(report))
    correction = digest(fit)
    rows = []
    for seed in range(641001, 641005):
        result = audit_dir / f"standing-{seed}.json"
        subprocess.run(
            [
                *command,
                "--course-calibration",
                str(fit),
                "--standing-perturbation-seed",
                str(seed),
                "--output",
                str(result),
            ],
            check=True,
        )
        held = read(result)
        check_report(held, seed=seed, correction=correction)
        rows.extend(held["cases"])
    if digest(fit) != correction or digest(policy) != signature["controller"] or digest(packed) != signature["reference"]:
        raise ValueError("Course inputs changed during evaluation")
    passed = sum(
        r["completed"]
        and r["post_acceleration_median_mps"] >= 2.0
        and r["post_acceleration_p10_mps"] >= 1.7
        and r["final_two_seconds_mean_mps"] >= 2.0
        and r["max_lateral_deviation_m"] <= 3.0
        for r in rows
    )
    if passed == len(rows) == 24:
        write(output, read(fit))
    write(
        done,
        dict(
            signature=signature,
            accepted=passed == len(rows) == 24,
            passed=passed,
            conditions=len(rows),
            calibration_sha256=correction,
        ),
    )
    check_output(passed == len(rows) == 24)


def prepare_command_calibration(work, policy, reference, course):
    """Calibrate the slow course for a newly trained controller, then score a continuous command sequence."""
    import os
    from pathlib import Path
    import subprocess
    import sys
    from pm01.paths import digest, read, write
    from pm01.run_command_series import slowdown_bias

    if not course.is_file():
        return
    signatures = dict(
        policy_sha256=digest(policy), reference_sha256=digest(reference), calibration_sha256=digest(course)
    )
    folder = course.parent / ("command-audit-" + signatures["policy_sha256"][:12])
    folder.mkdir(exist_ok=True)
    fit = folder / "slowdown.json"
    score = folder / "sequence.json"
    stamp = folder / "decision.json"
    sources = {
        name: digest(Path(__file__).with_name(name + ".py"))
        for name in (
            "run_command_series",
            "run_turn_probe",
            "run_course",
            "run_stride",
            "sim",
            "evaluate",
            "plant",
        )
    }
    if stamp.is_file():
        saved = read(stamp)
        if (
            saved.get("signatures") == signatures
            and saved.get("sources") == sources
            and fit.is_file()
            and saved.get("fit_sha256") == digest(fit)
            and (not saved.get("score_sha256") or score.is_file() and saved["score_sha256"] == digest(score))
        ):
            return
    env = {**os.environ, "PM01_WORK": str(work)}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pm01.run_turn_probe",
            "--policy",
            str(policy),
            "--reference",
            str(reference),
            "--calibration",
            str(course),
            "--seed",
            "745000",
            "--slowdown",
            "--output",
            str(fit),
        ],
        check=True,
        env=env,
    )
    outcome = dict(signatures=signatures, sources=sources, fit_sha256=digest(fit), accepted=False)
    try:
        slowdown_bias(fit, signatures)
    except ValueError as exc:
        write(stamp, {**outcome, "fit_rejection": str(exc)})
        return
    schedule = ((5, 2.2, 0), (5, 2.2, 30), (5, 1.4, 30), (6, 1.4, -20), (5, 0, -20), (8, 2.2, 0))
    command = [
        sys.executable,
        "-m",
        "pm01.sim",
        "--work",
        str(work),
        "--mode",
        "planner",
        "--policy",
        str(policy),
        "--run-reference",
        str(reference),
        "--course-calibration",
        str(course),
        "--slowdown-calibration",
        str(fit),
        "--repeat-stride",
        "--official-run-start",
        "--causal-commands",
        "--standing-perturbation-seed",
        "745013",
        "--output",
        str(score),
    ]
    for duration, speed, heading in schedule:
        radians = str(float(np.deg2rad(heading)))
        command.extend(["--command", str(duration), str(speed), radians, radians])
    subprocess.run(command, check=True, env=env)
    rows = read(score)["cases"]
    write(
        stamp,
        {**outcome, "score_sha256": digest(score), "accepted": len(rows) == 6 and all(r["passed"] for r in rows)},
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from pm01.paths import read, write

    p = argparse.ArgumentParser(description="Calibrate PM01 reference heading on six running trials")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    write(a.output, calibration(read(a.report)))
