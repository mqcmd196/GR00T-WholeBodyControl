"""Measure whether a physically simulated rise can finish after the reference tracking limit is crossed."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_stand_handoff import HOLD_TICKS, StandHandoff, StandingProbe, final_pose_hold, hold_metrics
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


@torch.inference_mode()
def replay(panel_path, report_path, teacher):
    report = read(report_path)
    if (report["plan"] != digest(panel_path) or report["teacher"] != digest(teacher)
            or report["start_frames"] != [0] or report["split"] not in ("validation", "train")):
        raise ValueError("Expected the original stationary SDK evaluation of the supplied teacher")
    rows = [r for r in read(panel_path)["motions"] if r["split"] == report["split"]]
    cfg = settings()
    sdk = StandingProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    sdk.seed = 0
    torch.set_num_threads(1)
    actor = load_actor(teacher, student=False)
    refs = load_floor_references(cfg, rows)
    windows = {r["key"]: source_interval(r) for r in rows}
    seen = set()
    cases = []
    for original in report["cases"]:
        if (original["seed"] != 0 or original["damping"] != "sdk" or original["delay_ms"] not in (0, 40)
                or original["controller"] != "teacher"):
            continue
        key = original["clip"]
        delay = original["delay_ms"]
        signature = (*windows[key], delay)
        if signature in seen:
            continue
        seen.add(signature)
        source = refs[key]
        boundary = len(source["future"])
        ref = final_pose_hold(source)
        ctl = StandHandoff(actor, None, boundary)
        outcome = simulate(sdk, cfg, ctl, ref, delay // 20, observe_after_failure=True)
        if (outcome["simulated_ticks"] != boundary + HOLD_TICKS or original["switch_tick"] is not None
                or original["start_frame"] != 0 or outcome["first_failure"] != original["first_failure"]
                or outcome["survival_s"] != original["survival_s"]):
            raise ValueError(f"Replay diverged from the original run at its first threshold crossing: {signature}")
        free = hold_metrics(sdk, ctl, finished=True)
        physical_hold = free["strict_hold"]
        if (outcome["completed"] and physical_hold) != original["strict_hold"]:
            raise ValueError(f"Changed strict tracking and hold result: {signature}")
        tracked_ticks = round(outcome["survival_s"] * 50)
        loads = max(sdk.early_loads[:tracked_ticks + 1], key=lambda body: sum(body.values()))
        tracked_start = dict(floor_start=bool(sdk.initial_height < .45 and
                                              set.union(*sdk.early[:tracked_ticks + 1]) - sdk.feet),
                             early_peak_nonfoot_load_n={sdk.m.body(i).name: v for i, v in loads.items()},
                             early_peak_nonfoot_weight_fraction=sum(loads.values()) / sdk.weight_n)
        if loaded_regions(tracked_start) != loaded_regions(original):
            raise ValueError(f"Changed starting ground loads: {signature}")
        z = np.asarray(sdk.observed)[:, 2]
        cases.append(dict(clip=key, source=signature[0], span=signature[1], delay_ms=delay, loaded=loaded_regions(free),
                          tracking_survival_s=outcome["survival_s"], tracking_completed=outcome["completed"],
                          first_failure=outcome["first_failure"], simulated_s=outcome["simulated_ticks"] / 50,
                          max_pelvis_height_m=float(z[:boundary].max()), end_of_source_height_m=float(z[boundary-1]),
                          task_rise=ctl.source_recovered, task_hold=physical_hold, strict_tracking_hold=original["strict_hold"],
                          upright_hold_ticks=free["upright_feet_only_ticks"], max_drift_m=free["max_drift_m"]))
    if seen != {(*window, delay) for window in windows.values() for delay in (0, 40)}:
        raise ValueError("Incomplete stationary SDK comparison")
    return dict(panel=digest(panel_path), original=digest(report_path), teacher=digest(teacher), split=report["split"],
                startup_seed=0, damping="sdk", delays_ms=[0, 40], hold_ticks=HOLD_TICKS,
                continues_after_first_tracking_failure=True, independent_test_used=False, cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "report", "teacher", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    write(a.output, replay(a.panel, a.report, a.teacher))
