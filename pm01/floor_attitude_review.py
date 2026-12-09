"""Replay loaded floor starts and measure tilt and vertical twist at the original first failure."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings
from pm01.floor_stand_handoff import HOLD_TICKS, StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions, measured_support, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def attitude_angles(actual, reference):
    """Quaternion inputs are wxyz. Twist is undefined when the vertical is exactly reversed."""
    relative = rot(actual) * rot(reference).inv()
    _, _, z, w = relative.as_quat()
    vertical_cosine = relative.as_matrix()[2, 2]
    return dict(total=float(relative.magnitude()), tilt=float(np.arccos(np.clip(vertical_cosine, -1., 1.))),
                vertical_twist=float(2 * np.arctan2(abs(z), abs(w))) if np.hypot(z, w) > 1e-10 else None)


class AttitudeProbe(StandingProbe):
    def errors(self, data, ref, t):
        self.angles = attitude_angles(data.xquat[self.base], ref["root_quat_w"][t])
        return super().errors(data, ref, t)


@torch.inference_mode()
def replay(report_path, plan_path, teacher_path):
    raw, plan = read(report_path), read(plan_path)
    if (raw["split"] not in ("train", "validation") or raw["teacher"] != digest(teacher_path)
            or raw["plan"] != digest(plan_path) or raw["start_frames"] != [0]
            or raw["hold_ticks"] != HOLD_TICKS or "walking_bank_sha256" in raw):
        raise ValueError("Expected matched stationary direct-teacher trials with a two-second hold")
    measured_support(raw, plan, "teacher")
    rows = [r for r in plan["motions"] if r["split"] == raw["split"]]
    catalog = {r["key"]: r for r in rows}
    cfg = settings()
    sdk = AttitudeProbe(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
                           ).joint_override_converter_param.damping_clamp
    drives = {"nominal": nominal, "sdk": nominal.clip(*clamp)}
    torch.set_num_threads(1)
    actor = load_actor(teacher_path, student=False)
    refs = load_floor_references(cfg, rows)
    seen, results = set(), []
    for c in raw["cases"]:
        if c["controller"] != "teacher":
            continue
        source, frames = source_interval(catalog[c["clip"]])
        key = source, frames, c["seed"], c["delay_ms"], c["damping"]
        regions = loaded_regions(c)
        if key in seen or not regions or c["first_failure"] is None:
            continue
        if c["start_frame"] != 0 or c["switch_tick"] is not None or c["delay_ms"] not in (0, 20, 40):
            raise ValueError("Unexpected start phase, handoff or delay")
        seen.add(key)
        sdk.seed, sdk.kd = c["seed"], drives[c["damping"]]
        original = refs[c["clip"]]
        case = measure_hold(sdk, cfg, StandHandoff(actor, None, len(original["future"])),
                            final_pose_hold(original), c["delay_ms"])
        failure = case["first_failure"]
        if (not failure or case["survival_s"] != c["survival_s"] or failure["reasons"] != c["first_failure"]["reasons"]
                or loaded_regions(case) != regions or
                not np.isclose(sdk.angles["total"] ** 2, c["first_failure"]["errors"]["anchor_ori_full"], atol=1e-6)):
            raise ValueError(f"Matched physical trial did not reproduce for {key}")
        results.append(dict(condition=key, angles_rad=sdk.angles, first_limits=failure["reasons"],
                            support_regions=regions))
    orient = [r["angles_rad"] for r in results if "anchor_ori_full" in r["first_limits"]]
    twist = [r["vertical_twist"] for r in orient if r["vertical_twist"] is not None]
    threshold = cfg.manager_env.terminations.anchor_ori_full.params.threshold
    return dict(cases=results, loaded_failures=len(results), orientation_failures=len(orient),
                tilt_alone_exceeds=sum(r["tilt"] ** 2 > threshold for r in orient),
                twist_alone_exceeds=sum(t ** 2 > threshold for t in twist),
                median_tilt_rad=median(r["tilt"] for r in orient) if orient else None,
                median_twist_rad=median(twist) if twist else None, undefined_twist=len(orient) - len(twist),
                parent=digest(report_path), plan=digest(plan_path), teacher=digest(teacher_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("report", "plan", "teacher", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    write(args.output, replay(args.report, args.plan, args.teacher))
