"""Compare the same perturbed training starts in the SDK, before and after restoring clearance."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.evaluate import settings
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_pose_command import MeasuredStart
from pm01.modalities import load_actor
from pm01.multimotion_audit import MotionAudit
from pm01.paths import SDK, read, write, digest


@torch.inference_mode()
def probe(work, corrected, output):
    torch.set_num_threads(1)
    targets = read(corrected / "stationary-clearances.json")
    panel = work / "lying-training-panel.json"
    ck = work / "teacher/last.pt"
    if targets["panel"] != digest(panel) or digest(work / "floor_resets.json") != targets["resets"]:
        raise ValueError("The training recordings or stationary phases differ")
    cfg = settings()
    sdk = MeasuredStart(cfg)
    sdk.seed, sdk.expected = 0, None
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    reset = OmegaConf.load(work / "teacher/train.yaml").manager_env.commands.motion
    rows = read(panel)["motions"]
    if any(row["split"] != "train" for row in rows):
        raise ValueError("Use only training sources for this physical diagnostic")
    refs = load_floor_references(cfg, rows)
    geom = MotionAudit(work / "assets")
    model = geom.model
    order = [sdk.names.index(model.joint(j).name) for j in range(1, model.njnt)]
    joint_limits = model.jnt_range[1:][np.argsort(order)]
    mid = joint_limits.mean(axis=1, keepdims=True)
    limits = mid + .9 * (joint_limits - mid)
    actor = load_actor(ck, student=False)
    rng = np.random.default_rng(517439)
    cases = []
    for k, starts in sorted(targets["targets"].items()):
        if starts.keys() != {"0"}:
            raise ValueError("Expected frame-zero stationary exercise starts")
        source = refs[k]
        reference = final_pose_hold(source)
        pos = source["root_pos_w"][0] + [rng.uniform(*reset.pose_range[axis]) for axis in "xyz"]
        angles = [rng.uniform(*reset.pose_range[axis]) for axis in ("roll", "pitch", "yaw")]
        rotation = (Rotation.from_euler("xyz", angles)
                    * Rotation.from_quat(source["root_quat_w"][0], scalar_first=True)).as_quat(scalar_first=True)
        q = np.clip(source["dof_pos"][0] + rng.uniform(*reset.joint_position_range, 24), *limits.T)
        floor = geom.floor_heights(np.r_[pos, rotation, q[order]][None]).min()
        shift = starts["0"] - floor
        for variant, displacement in [("raw", 0.), ("aligned", shift)]:
            xyz = pos.copy()
            xyz[2] += displacement
            sdk.physical_start = dict(source, root_pos_w=xyz[None], root_quat_w=rotation[None], dof_pos=q[None])
            # RestingFloorStart zeroes all velocities. The actor still sees the original target.
            for delay in (0, 40):
                row = measure_hold(sdk, cfg, StandHandoff(actor, None, len(source["future"])), reference, delay)
                cases.append(dict(key=k, variant=variant, shift_m=float(displacement), raw_clearance_m=float(floor),
                                  delay_ms=delay, **row))
    summary = {}
    for variant in ("raw", "aligned"):
        group = [r for r in cases if r["variant"] == variant]
        summary[variant] = dict(conditions=len(group), rises=sum(r["source_recovered"] for r in group),
                              holds=sum(r["strict_hold"] for r in group),
                              first_failure_mean_survival_s=float(np.mean([r["survival_s"] for r in group])))
    write(output, dict(panel=digest(panel), teacher=digest(ck), target_table=digest(corrected / "stationary-clearances.json"),
                       seed=517439, validation_used=False, summary=summary, cases=cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "corrected", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    args = p.parse_args()
    probe(args.work, args.corrected, args.output)
