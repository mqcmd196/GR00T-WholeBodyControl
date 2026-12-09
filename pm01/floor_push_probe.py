"""Measure limb loading and vertical motion during the rising phase of stationary SDK starts."""

import argparse
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_com_lift import reference_com_height
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class PushProbe(StandingProbe):
    def init(self, ref):
        self.push = []
        return super().init(ref)

    def errors(self, data, ref, t):
        errors = super().errors(data, ref, t)
        ref_z = ref["root_pos_w"][t, 2]
        ref_vz = ref["body_lin_vel_w"][t, 0, 2]
        if t >= self.source_end or ref_z >= .55 or max(ref_vz, self.target_com_vz[t]) <= .1:
            return errors
        normal = np.empty(6)
        groups = Counter()
        for i, contact in enumerate(data.contact):
            if contact.dist > 0 or self.floor not in contact.geom:
                continue
            other = contact.geom2 if contact.geom1 == self.floor else contact.geom1
            name = self.m.body(self.m.geom_bodyid[other]).name
            label = next((s for s in ("ELBOW", "KNEE", "FOOT", "ANKLE") if s in name), "OTHER")
            mujoco.mj_contactForce(self.m, data, i, normal)
            groups[label] += max(0., normal[0]) * abs(contact.frame[2]) / self.weight_n
        distal = sum(v for k, v in groups.items() if k != "OTHER")
        mujoco.mj_subtreeVel(self.m, data)
        self.push.append(dict(t=t, z=float(data.xpos[self.base, 2]), vz=float(data.qvel[2]),
                              target_z=float(ref_z), target_vz=float(ref_vz), limbs=distal,
                              com_vz=float(data.subtree_linvel[0, 2]), target_com_vz=float(self.target_com_vz[t]),
                              other=groups["OTHER"], loads=dict(groups)))
        return errors


@torch.inference_mode()
def replay(panel, report, teacher):
    recorded = read(report)
    if (recorded["plan"] != digest(panel) or recorded["teacher"] != digest(teacher)
            or recorded["split"] not in ("train", "validation") or recorded["start_frames"] != [0]):
        raise ValueError("Expected the original SDK evaluation at rest")
    rows = [r for r in read(panel)["motions"] if r["split"] == recorded["split"]]
    windows = {r["key"]: source_interval(r) for r in rows}
    cfg = settings()
    sdk = PushProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    sdk.seed = 0
    torch.set_num_threads(1)
    actor = load_actor(teacher, student=False)
    refs = load_floor_references(cfg, rows)
    seen, cases = set(), []
    for c in recorded["cases"]:
        k = c["clip"]
        ident = (windows[k], c["delay_ms"])
        if (c["controller"] != "teacher" or c["damping"] != "sdk" or c["seed"] != 0
                or c["delay_ms"] not in (0, 40) or ident in seen):
            continue
        seen.add(ident)
        sdk.source_end = len(refs[k]["future"])
        ref = refs[k]
        qpos = np.zeros((sdk.source_end, sdk.m.nq))
        qpos[:, :3], qpos[:, 3:7], qpos[:, sdk.q] = ref["root_pos_w"], ref["root_quat_w"], ref["dof_pos"]
        sdk.target_com_vz = np.gradient(reference_com_height(sdk.m, qpos), .02)
        metrics = measure_hold(sdk, cfg, StandHandoff(actor, None, sdk.source_end),
                               final_pose_hold(refs[k]), c["delay_ms"])
        if any(metrics[key] != c[key] for key in ("first_failure", "survival_s", "source_recovered", "strict_hold")):
            raise ValueError(f"Original SDK measurements did not reproduce for {ident}")
        cases.append(dict(clip=k, source=windows[k][0], delay=c["delay_ms"], initial_load=loaded_regions(metrics),
                          held=c["strict_hold"], survived=c["survival_s"], frames=sdk.push))
    if seen != {(window, delay) for window in windows.values() for delay in (0, 40)}:
        raise ValueError("Missing training or validation reset")
    return dict(teacher=digest(teacher), panel=digest(panel), report=digest(report), split=recorded["split"], cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "report", "teacher", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    write(a.output, replay(a.panel, a.report, a.teacher))
