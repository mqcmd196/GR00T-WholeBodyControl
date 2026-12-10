"""Diagnose the remaining floor rise from a later, still-low training pose."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold, remaining_reference
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def ascent_entry(height):
    if height.ndim != 1 or not len(height) or not np.isfinite(height).all():
        raise ValueError("Invalid reference pelvis trajectory")
    if height[0] >= .45:
        return None
    high = np.flatnonzero(height > .65)
    if not len(high):
        return None
    low = height[:high[0]]
    crossings = np.flatnonzero(low >= (height[0] + .45) / 2)
    if not len(crossings):
        return None
    tick = int(crossings[0])
    return tick if tick >= 5 and height[tick] < .45 else None


@torch.inference_mode()
def replay(work, panel, reports, output):
    torch.set_num_threads(1)
    teacher = work / "teacher/last.pt"
    checkpoint = digest(teacher)
    training = read(work / "lying-training-panel.json")["motions"]
    source_panel = {r["key"]: r for r in read(panel)["motions"] if r["split"] == "train"}
    cases = {}
    for path in reports:
        report = read(path)
        if report["teacher"] != checkpoint or report["split"] != "train" or report["start_frames"] != [0]:
            raise ValueError("Expected a measured training panel for the frozen teacher")
        if digest(panel) != report["plan"]:
            raise ValueError("Training report and panel differ")
        for row in report["cases"]:
            if row["controller"] == "teacher" and row["damping"] == "sdk" and row["delay_ms"] in (0, 40):
                key = row["clip"], row["seed"], row["delay_ms"]
                if key in cases:
                    raise ValueError("Duplicate baseline case")
                cases[key] = row
    rows = [m for m in training if m["key"] in source_panel and m["sha256"] == source_panel[m["key"]]["sha256"]]
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("No matching training windows")
    cfg = settings()
    refs = load_floor_references(cfg, rows)
    actor = load_actor(teacher, student=False)
    sdk = StandingProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    result, skipped = [], []
    for motion in rows:
        key = motion["key"]
        ref = refs[key]
        start = ascent_entry(ref["root_pos_w"][:, 2])
        if start is None:
            skipped.append(key)
            continue
        tail = remaining_reference(ref, start)
        boundary = len(tail["future"])
        target = final_pose_hold(tail)
        for seed in (0, 942031):
            sdk.seed = seed
            for delay in (0, 40):
                baseline = cases[key, seed, delay]
                outcome = measure_hold(sdk, cfg, StandHandoff(actor, None, boundary), target, delay)
                result.append(dict(clip=key, source=source_interval(motion)[0], seed=seed, delay_ms=delay,
                                   entry_tick=start, initial_pelvis_m=float(ref["root_pos_w"][0, 2]),
                                   entry_pelvis_m=float(ref["root_pos_w"][start, 2]),
                                   original_loaded=loaded_regions(baseline), later_loaded=loaded_regions(outcome),
                                   original=baseline, later=outcome))
    write(output, dict(teacher=checkpoint, panel=digest(panel), reports={str(p):digest(p) for p in reports},
                       matched_windows=len(rows), excluded_no_entry=skipped, cases=result, split="train"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "panel", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--report", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    replay(args.work, args.panel, args.report, args.output)
