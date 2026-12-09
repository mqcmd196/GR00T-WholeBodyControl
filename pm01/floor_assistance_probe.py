"""Measure a training-only pelvis support in the serial SDK, keeping all physical tracking limits active."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings
from pm01.floor_assistance import pelvis_wrench
from pm01.floor_stand_handoff import StandingProbe, StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class GuidedRise(StandHandoff):
    def __init__(self, actor, boundary):
        super().__init__(actor, None, boundary)
        self.applied_ticks = 0
        self.peak = np.zeros(2)

    def at(self, obs, ref, t, data, sdk):
        def tensor(value):
            return torch.as_tensor(np.asarray(value, dtype=np.float64)).unsqueeze(0)

        force, torque = pelvis_wrench(
            tensor(data.xpos[sdk.base, 2]), tensor(ref["root_pos_w"][t, 2]), tensor(data.qvel[2]),
            tensor(ref["body_lin_vel_w"][t, 0, 2]), tensor(data.xquat[sdk.base]), tensor(ref["root_quat_w"][t]),
            tensor(rot(data.xquat[sdk.base]).apply(data.qvel[3:6])), tensor(ref["body_ang_vel_w"][t, 0]),
            tensor(sdk.weight_n), torch.tensor([t < self.end]), 1.,
        )
        wrench = data.xfrc_applied[sdk.base]
        wrench[:3], wrench[3:] = force[0].numpy(), torque[0].numpy()
        self.applied_ticks += int(np.any(wrench))
        self.peak = np.maximum(self.peak, [np.linalg.norm(wrench[:3]), np.linalg.norm(wrench[3:])])
        return super().at(obs, ref, t, data, sdk)


@torch.inference_mode()
def compare_training_starts(plan, teacher, output):
    rows = read(plan)["motions"]
    if not rows or any(r["family"] != "floor" or r["split"] != "train" for r in rows):
        raise ValueError("Expected only floor training references")
    rows = [r for r in rows if "mirror_of" not in r]
    if len({(r["source"], tuple(r["frames"])) for r in rows}) != len(rows) or not rows:
        raise ValueError("Expected unique original training intervals")
    torch.set_num_threads(1)
    cfg = settings()
    sdk = StandingProbe(cfg)
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*clamp.joint_override_converter_param.damping_clamp)
    actor = load_actor(teacher, student=False)
    refs = load_floor_references(cfg, rows)
    cases = []
    for row in rows:
        source = refs[row["key"]]
        boundary = len(source["future"])
        ref = final_pose_hold(source)
        for seed in (0, 941035):
            sdk.seed = seed
            for delay in (0, 40):
                guided = GuidedRise(actor, boundary)
                baseline = measure_hold(sdk, cfg, StandHandoff(actor, None, boundary), ref, delay)
                assisted = measure_hold(sdk, cfg, guided, ref, delay)
                cases.append(dict(clip=row["key"], subject=row["subject"], seed=seed, delay=delay,
                                  control=baseline, assisted=assisted, active_ticks=guided.applied_ticks,
                                  peak=guided.peak.tolist()))
    write(output, dict(cases=cases, teacher=digest(teacher), panel=digest(plan), training_only=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "teacher", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    compare_training_starts(args.plan, args.teacher, args.output)
