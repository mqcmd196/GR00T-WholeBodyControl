"""Replay SDK floor trials and measure how sensed pelvis motion changes the commanded joint angles."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class PelvisComparison(StandHandoff):
    """Advance physics with the original action; change one observation at a time for comparison."""

    def __init__(self, actor, boundary):
        super().__init__(actor, None, boundary)
        self.ticks = 0
        self.input_error = np.zeros(2)
        self.target_change = np.zeros((2, 24))

    def at(self, obs, ref, t, data, sdk):
        original = super().at(obs, ref, t, data, sdk)
        actual = obs["measured_pelvis_vertical"]
        desired = actual.new_tensor([ref["root_pos_w"][t, 2], ref["body_lin_vel_w"][t, 0, 2]])
        if t < self.end and max(desired[0].item(), actual[0, 0, 0].item()) < .45:
            self.ticks += 1
            self.input_error += (desired - actual).abs().flatten().numpy()
            for i in range(2):
                values = actual.clone()
                values[..., i] = desired[i]
                alternate = self.rise(dict(obs, measured_pelvis_vertical=values))
                delta = (original.clamp(-20, 20) - alternate.clamp(-20, 20)).abs().flatten().numpy()
                self.target_change[i] += delta * sdk.scale
        return original


@torch.inference_mode()
def replay(report_path, plan_path, teacher_path):
    report, plan = read(report_path), read(plan_path)
    if (report["plan"] != digest(plan_path) or report["teacher"] != digest(teacher_path)
            or report["split"] not in ("validation", "train") or report["start_frames"] != [0]):
        raise ValueError("Expected a matched stationary training or validation report for this teacher")
    rows = [r for r in plan["motions"] if r["split"] == report["split"]]
    names = {r["key"]: source_interval(r) for r in rows}
    cfg = settings()
    sdk = StandingProbe(cfg)
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*clamp.joint_override_converter_param.damping_clamp)
    sdk.seed = 0
    torch.set_num_threads(1)
    actor = load_actor(teacher_path, student=False)
    if not actor.actor_module.measured_pelvis:
        raise ValueError("Expected a teacher trained with measured pelvis state")
    refs = load_floor_references(cfg, rows)
    seen, cases = set(), []
    for case in report["cases"]:
        delay = case["delay_ms"]
        if case["controller"] != "teacher" or case["seed"] != 0 or case["damping"] != "sdk" or delay not in (0, 40):
            continue
        clip = case["clip"]
        key = (*names[clip], delay)
        if key in seen:
            continue
        seen.add(key)
        ref = refs[clip]
        controller = PelvisComparison(actor, len(ref["future"]))
        measured = measure_hold(sdk, cfg, controller, final_pose_hold(ref), delay)
        if (case["start_frame"] != 0 or case["switch_tick"] is not None
                or any(measured[k] != case[k] for k in ("survival_s", "strict_hold", "first_failure"))):
            raise ValueError(f"Physical replay did not reproduce the recorded teacher for {key}")
        cases.append(dict(clip=clip, delay_ms=delay, low_ticks=controller.ticks,
                          summed_absolute_input_error=controller.input_error.tolist(),
                          summed_absolute_target_change_rad=controller.target_change.tolist()))
    if seen != {(*interval, delay) for interval in names.values() for delay in (0, 40)}:
        raise ValueError("The report is missing paired zero-seed SDK trials")
    ticks = sum(c["low_ticks"] for c in cases)
    if not ticks:
        raise ValueError("No low-pelvis frames")
    input_error = np.sum([c["summed_absolute_input_error"] for c in cases], axis=0) / ticks
    target_change = np.sum([c["summed_absolute_target_change_rad"] for c in cases], axis=0) / ticks
    return dict(teacher=report["teacher"], source_report=digest(report_path), plan=report["plan"],
                inputs=["height_m", "vertical_speed_m_s"], joint_names=sdk.names, conditions=len(cases),
                low_ticks=ticks, mean_absolute_input_error=input_error.tolist(),
                mean_absolute_target_change_rad=target_change.tolist(), cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "plan", "teacher", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write(args.output, replay(args.report, args.plan, args.teacher))
