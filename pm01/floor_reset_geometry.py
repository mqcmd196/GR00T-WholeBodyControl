"""Measure the ground clearance of stationary floor starts after pose randomization."""

import argparse
from pathlib import Path

import joblib
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


def ground_clearances(audit, panel, resets):
    """Index the nominal collision clearance of low, supported training poses by motion and tick."""
    targets = {}
    phases = read(resets)["phases"]
    for row in read(panel)["motions"]:
        key = row["key"]
        if (row["split"] != "train" or key in targets or key not in phases
                or row["family"] != "floor" or digest(row["path"]) != row["sha256"]):
            raise ValueError(f"Unexpected floor reset source {key}")
        item = joblib.load(row["path"])
        if item["fps"] != 50:
            raise ValueError("Expected 50 Hz PM01 references")
        pose = np.concatenate([item[k] for k in ("root_trans_offset", "root_rot", "dof")], axis=1)
        target = {}
        for tick in phases[key]:
            q = pose[tick].astype(np.float64)
            bottom = float(audit.floor_heights(q[None]).min())
            if q[2] < .45 and -.001 <= bottom <= .015:
                target[tick] = (q, bottom)
        targets[key] = target
    return targets


def first_step(audit, pose):
    """Read initial vertical floor force and free-base velocity after one 2 ms physics step."""
    m = audit.model
    d = audit.data
    mujoco.mj_resetData(m, d)
    d.qpos[:] = pose
    mujoco.mj_forward(m, d)
    floor = m.geom("audit_floor").id
    wrench = np.empty(6)
    force = 0.
    for i, contact in enumerate(d.contact):
        if floor in contact.geom and contact.dist <= 0:
            mujoco.mj_contactForce(m, d, i, wrench)
            force += max(0., wrench[0]) * abs(contact.frame[2])
    mujoco.mj_step(m, d)
    return [force / (m.body_mass.sum() * abs(m.opt.gravity[2])), float(d.qvel[2])]


def diagnose(work, output, samples=32):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(work / "teacher/train.yaml").manager_env.commands.motion
    audit = MotionAudit(work / "assets")
    if not np.isclose(audit.model.opt.timestep, .002) or samples < 1:
        raise ValueError("Expected a 2 ms model and positive sample count")
    targets = ground_clearances(audit, work / "lying-training-panel.json", work / "floor_resets.json")
    rng = np.random.default_rng(514971)
    joint_limits = audit.model.jnt_range[1:]
    mid = joint_limits.mean(axis=1, keepdims=True)
    limits = mid + .9 * (joint_limits - mid)
    records = []
    for key, starts in targets.items():
        for tick, (nominal, target) in starts.items():
            poses = np.repeat(nominal[None], samples, axis=0)
            for k,axis in enumerate("xyz"):
                poses[:, k] += rng.uniform(*cfg.pose_range[axis], size=samples)
            angles = np.column_stack([rng.uniform(*cfg.pose_range[axis], size=samples) for axis in ("roll","pitch","yaw")])
            quaternion = Rotation.from_euler("xyz", angles) * Rotation.from_quat(nominal[3:7], scalar_first=True)
            poses[:, 3:7] = quaternion.as_quat(scalar_first=True)
            poses[:, 7:] = np.clip(poses[:, 7:] + rng.uniform(*cfg.joint_position_range, (samples,24)), *limits.T)
            raw = audit.floor_heights(poses).min(1)
            aligned = poses.copy()
            aligned[:, 2] += target - raw
            check = audit.floor_heights(aligned).min(1)
            if not np.allclose(check, target, atol=1.e-7):
                raise ValueError("Vertical translation did not restore the reference clearance")
            for i in range(samples):
                records.append(dict(key=key, tick=tick, draw=i, target_m=target, raw_m=raw[i],
                    aligned_m=check[i], raw_initial_force_bw_and_vz=first_step(audit, poses[i]),
                    aligned_initial_force_bw_and_vz=first_step(audit, aligned[i])))
    if not records:
        raise ValueError("Missing stationary training poses with floor support")
    def summary(kind):
        dist = np.array([row[kind+"_m"] for row in records])
        forces, velocity = np.array([row[kind+"_initial_force_bw_and_vz"] for row in records]).T
        return dict(penetrating_5mm=int((dist<-.005).sum()), airborne_15mm=int((dist>.0150001).sum()),
                    clearance_p05_m=float(np.quantile(dist,.05)), normal_force_p95_bw=float(np.quantile(forces,.95)),
                    initial_vertical_speed_p95_m_s=float(np.quantile(velocity,.95)))
    write(output, dict(references=digest(work/"lying-training-panel.json"), training_reset_count=len(records),
          nominal_phases=sum(map(len, targets.values())), samples_per_phase=samples,
          raw=summary("raw"), aligned=summary("aligned"), cases=records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    diagnose(a.work, a.output)
