"""Probe low floor rises with a short receding-horizon correction in the official PM01 SDK."""

import argparse
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.evaluate import rot, settings
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance


INTERVAL = 3
HORIZON = 6
PROBE_RAD = .06
BOUND_RAD = .24
JOINTS = tuple(f"{joint}_{side}" for joint in (
    "HIP_PITCH", "HIP_ROLL", "KNEE_PITCH", "ANKLE_PITCH", "SHOULDER_PITCH", "SHOULDER_ROLL", "ELBOW_PITCH"
) for side in ("L", "R"))


def tracking_residual(sdk, data, ref, tick):
    """Dimensionless orientation, pelvis height and aligned end-effector displacement."""
    target_pos = ref["root_pos_w"][tick]
    relative = rot(data.xquat[sdk.base]) * rot(ref["root_quat_w"][tick]).inv()
    z, w = relative.as_quat()[2:]
    yaw = Rotation.from_rotvec([0., 0., 2 * np.arctan2(z, w)])
    anchor = data.xpos[sdk.base].copy()
    anchor[2] = target_pos[2]
    targets = yaw.apply(ref["body_pos_w"][tick, sdk.ee_ref] - target_pos) + anchor
    errors = data.xpos[sdk.ee] - targets
    return np.r_[relative.as_rotvec() / np.sqrt(.2), (data.xpos[sdk.base, 2] - target_pos[2]) / .15,
                 errors[:2].ravel() / .2, errors[2:, 2] / .15]


class PredictiveRise(StandHandoff):
    """Predict on a copy of the physical state, then apply only the first block of commands."""

    def __init__(self, teacher, boundary, sdk, delay_ticks):
        super().__init__(teacher, None, boundary)
        names = [n.split("_", 1)[1] for n in sdk.names]
        self.cols = np.array([names.index(n) for n in JOINTS])
        self.delay = delay_ticks
        self.pending = None
        self.shadow = mujoco.MjData(sdk.m)
        self.correction = np.zeros(24)
        self.tick_budget = 0
        self.predicted_next = None
        self.solves = self.nonzero = self.active_ticks = self.readbacks = 0
        self.max_prediction_error = self.max_correction = 0.
        self.base_cost = self.selected_cost = 0.

    def plan(self, sdk, data, action, ref, t):
        # The future nominal targets follow the reference with the current teacher residual.
        count = self.delay + HORIZON
        ticks = np.arange(t, t + count)
        nominal = action + (ref["dof_pos"][ticks] - ref["dof_pos"][t]) / sdk.scale

        def forecast(offset):
            mujoco.mj_copyData(self.shadow, sdk.m, data)
            pending = deque(self.pending)
            adjustments = np.zeros(24)
            adjustments[self.cols] = offset / sdk.scale[self.cols]
            residuals = []
            for i, command in enumerate(nominal):
                advance(sdk, self.shadow, np.clip(command + adjustments, -20., 20.), pending)
                if i in (self.delay + INTERVAL - 1, count - 1):
                    residuals.append(tracking_residual(sdk, self.shadow, ref, ticks[i]))
            return np.concatenate(residuals)

        zero = np.zeros(len(self.cols))
        initial = forecast(zero)
        probes = np.eye(len(zero)) * PROBE_RAD
        jac = np.column_stack([(forecast(delta) - initial) / PROBE_RAD for delta in probes])
        # Dimensionless cost for joint corrections measured in radians.
        ridge = 1.
        proposed = np.linalg.solve(jac.T @ jac + ridge * np.eye(len(zero)), -jac.T @ initial)
        proposed *= min(1., BOUND_RAD / max(1e-12, np.abs(proposed).max()))
        cost = initial @ initial
        selected, best = zero, cost
        for factor in (1., .5):
            delta = proposed * factor
            result = forecast(delta)
            score = result @ result + ridge * (delta @ delta)
            if np.isfinite(score) and score < best:
                selected, best = delta, score
        self.solves += 1
        self.nonzero += int(np.any(selected))
        self.base_cost += cost
        self.selected_cost += best
        self.correction.fill(0)
        self.correction[self.cols] = selected
        self.max_correction = max(self.max_correction, float(np.abs(selected).max()))
        self.tick_budget = INTERVAL

    def at(self, obs, ref, t, data, sdk):
        result = super().at(obs, ref, t, data, sdk)
        if self.pending is None:
            self.pending = deque([data.qpos[sdk.q].copy() for _ in range(self.delay)])
        if self.predicted_next is not None:
            error = float(np.max(np.abs(np.r_[data.qpos, data.qvel] - self.predicted_next)))
            if not np.isfinite(error) or error > 1.e-7:
                raise ValueError(f"SDK next-state prediction error {error}")
            self.max_prediction_error = max(self.max_prediction_error, error)
            self.readbacks += 1
            self.predicted_next = None
        low = (t + self.delay + HORIZON <= self.end and ref["root_pos_w"][t, 2] < .55
               and data.xpos[sdk.base, 2] < .55)
        if low:
            if self.tick_budget == 0:
                self.plan(sdk, data, result.reshape(-1).numpy(), ref, t)
            result = result + result.new_tensor(self.correction / sdk.scale)
            self.tick_budget -= 1
            self.active_ticks += 1
        else:
            self.tick_budget = 0
        issued = result.reshape(-1).numpy().clip(-20, 20)
        if low:
            mujoco.mj_copyData(self.shadow, sdk.m, data)
            advance(sdk, self.shadow, issued, deque(self.pending))
            self.predicted_next = np.r_[self.shadow.qpos, self.shadow.qvel]
        self.pending.append(sdk.offset + sdk.scale * issued)
        self.pending.popleft()
        return result

    def receipt(self):
        return dict(solves=self.solves, changed_plans=self.nonzero, active_ticks=self.active_ticks,
                    one_tick_checks=self.readbacks, max_state_error=self.max_prediction_error,
                    max_correction_rad=self.max_correction, nominal_predicted_cost=self.base_cost,
                    chosen_predicted_cost=self.selected_cost)


@torch.inference_mode()
def evaluate(panel, report, teacher, clips, seeds, output):
    torch.set_num_threads(1)
    benchmark = read(report)
    if (benchmark["teacher"] != digest(teacher) or benchmark["plan"] != digest(panel)
            or benchmark["split"] != "train" or benchmark["start_frames"] != [0] or benchmark["hold_ticks"] != 100):
        raise ValueError("Expected a matching unassisted training panel and teacher")
    if output.exists() or not clips or len(clips) != len(set(clips)) or len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Supply a new output and distinct training clips and seeds")
    rows = [r for r in read(panel)["motions"] if r["split"] == "train" and r["key"] in clips]
    if {r["key"] for r in rows} != set(clips):
        raise ValueError("Requested entries must all belong to the training split")
    cases = {(c["clip"], c["seed"], c["delay_ms"]): c for c in benchmark["cases"]
             if c["controller"] == "teacher" and c["damping"] == "sdk"}
    cfg = settings()
    refs = load_floor_references(cfg, rows)
    sdk = StandingProbe(cfg)
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
                           ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    actor = load_actor(teacher, student=False)
    saved = dict(teacher=digest(teacher), panel=digest(panel), source_report=digest(report), split="train", cases=[])
    for clip in clips:
        ref = refs[clip]
        hold = final_pose_hold(ref)
        boundary = len(ref["future"])
        for seed in seeds:
            for ms in (0, 40):
                sdk.seed = seed
                baseline = measure_hold(sdk, cfg, StandHandoff(actor, None, boundary), hold, ms)
                original = cases[clip, seed, ms]
                if any(baseline[k] != original[k] for k in ("survival_s", "source_recovered", "strict_hold", "first_failure")):
                    raise ValueError(f"Teacher did not reproduce for {(clip, seed, ms)}")
                mpc = PredictiveRise(actor, boundary, sdk, ms // 20)
                physical = measure_hold(sdk, cfg, mpc, hold, ms)
                saved["cases"].append(dict(clip=clip, seed=seed, delay_ms=ms, baseline=baseline, predictive=physical,
                                           loaded_baseline=loaded_regions(baseline), loaded_predictive=loaded_regions(physical),
                                           predictions=mpc.receipt()))
                write(output.with_suffix(".partial.json"), saved)
    write(output, saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "report", "teacher", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 942031])
    evaluate(**vars(p.parse_args()))
