"""Measure the range of stationary training starts from which a demonstrated floor rise works."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.direct_teacher_observations import root_trajectory_features
from pm01.evaluate import rot, settings
from pm01.floor_prefix_replay import initial_features
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

SEEDS = (0, 942031)
DELAYS = (0, 40)
FRACTIONS = (0.25, 0.5, 1.0)


def align_reference(ref, target):
    """Express the donor trajectory in the target's horizontal frame, preserving gravity."""
    relative = rot(target["root_quat_w"][0]) * rot(ref["root_quat_w"][0]).inv()
    z, w = relative.as_quat()[2:]
    angle = 2 * np.arctan2(z, w) if np.hypot(z, w) > 1e-8 else 0.0
    yaw = Rotation.from_rotvec([0.0, 0.0, angle])
    offset = np.r_[target["root_pos_w"][0, :2], 0.0] - yaw.apply(np.r_[ref["root_pos_w"][0, :2], 0.0])
    aligned = dict(ref)
    for field in ("root_pos_w", "body_pos_w", "body_lin_vel_w", "body_ang_vel_w"):
        value = ref[field]
        moved = yaw.apply(value.reshape(-1, 3)).reshape(value.shape)
        if field.endswith("pos_w"):
            moved += offset
        aligned[field] = moved.astype(value.dtype)
    for field in ("root_quat_w", "body_quat_w"):
        value = ref[field]
        aligned[field] = (
            (yaw * rot(value.reshape(-1, 4)))
            .as_quat(scalar_first=True)
            .reshape(value.shape)
            .astype(value.dtype)
        )
    future = ref["future"]
    aligned["root_features"] = (
        root_trajectory_features(
            torch.from_numpy(aligned["root_pos_w"][future]), torch.from_numpy(aligned["root_quat_w"][future])
        )
        .flatten(1)
        .numpy()
    )
    return aligned, float(angle)


def contact_pose(probe, root, quaternion, joints):
    data = mujoco.MjData(probe.m)
    data.qpos[:3], data.qpos[3:7], data.qpos[probe.q] = root, quaternion, joints
    mujoco.mj_forward(probe.m, data)
    m = probe.m
    gap = min(
        mujoco.mj_geomDistance(m, data, probe.floor, g, 2.0, None)
        for g in range(m.ngeom)
        if m.geom_bodyid[g]
        and (
            (m.geom_contype[g] & m.geom_conaffinity[probe.floor])
            or (m.geom_conaffinity[g] & m.geom_contype[probe.floor])
        )
    )
    overlaps = {tuple(sorted(map(int, c.geom))): 0.0 for c in data.contact if probe.floor not in c.geom}
    for c in data.contact:
        if probe.floor not in c.geom:
            pair = tuple(sorted(map(int, c.geom)))
            overlaps[pair] = max(overlaps[pair], -float(c.dist))
    return float(gap), overlaps


def starting_pose(probe, donor, target, fraction):
    fields = ("root_pos_w", "root_quat_w", "dof_pos")
    start = [donor[k][0].astype(float) for k in fields]
    end = [target[k][0].astype(float) for k in fields]
    if fraction == 1.0:
        return target, 0.0
    r = rot(start[1])
    q = (Rotation.from_rotvec(fraction * (rot(end[1]) * r.inv()).as_rotvec()) * r).as_quat(scalar_first=True)
    pos = start[0] + fraction * (end[0] - start[0])
    joints = start[2] + fraction * (end[2] - start[2])
    raw, middle_contacts = contact_pose(probe, pos, q, joints)
    left, left_contacts = contact_pose(probe, *start)
    right, right_contacts = contact_pose(probe, *end)
    extra = max(
        (
            value - max(left_contacts.get(pair, 0.0), right_contacts.get(pair, 0.0))
            for pair, value in middle_contacts.items()
        ),
        default=0.0,
    )
    pos[2] += (1 - fraction) * left + fraction * right - raw
    temporary = dict(donor)
    for k, value in zip(fields, (pos, q, joints), strict=True):
        temporary[k] = value[None]
    return temporary, max(0.0, extra)


class PoseProbe(StandingProbe):
    reset_ref = None

    def init(self, ref):
        data = super().init(ref if self.reset_ref is None else self.reset_ref)
        self.actual_initial = np.r_[data.qpos, data.qvel]
        return data


def measured_training(work, rows, panels):
    measured = {}
    for group, panel in panels.items():
        r = read(work / f"sdk/{group}-2400.json")
        if (
            r["split"] != "train"
            or r["teacher"] != digest(work / "teacher/last.pt")
            or r["plan"] != digest(panel)
        ):
            raise ValueError("Training report inputs differ")
        verified = {m["key"]: m for m in read(panel)["motions"] if m["split"] == "train"}
        for c in r["cases"]:
            key = c["clip"]
            if (
                key not in rows
                or c["damping"] != "sdk"
                or c["delay_ms"] not in DELAYS
                or c["seed"] not in SEEDS
            ):
                continue
            if (
                verified[key]["sha256"] != rows[key]["sha256"]
                or c["controller"] != "teacher"
                or c["start_frame"] != 0
            ):
                raise ValueError("Unexpected training start or controller")
            cond = c["seed"], c["delay_ms"]
            if cond in measured.setdefault(key, {}):
                raise ValueError("Duplicate training case")
            measured[key][cond] = c
    if not measured or any(set(cs) != {(s, d) for s in SEEDS for d in DELAYS} for cs in measured.values()):
        raise ValueError("Incomplete training panel")
    return measured


@torch.inference_mode()
def run(work, original_panel, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    panel = read(work / "lying-training-panel.json")["motions"]
    rows = {r["key"]: r for r in panel}
    if any(r["split"] != "train" for r in panel) or len(rows) != len(panel):
        raise ValueError("Requires distinct train-only motion keys")
    cfg = settings()
    probe = PoseProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    probe.kd = probe.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    refs = load_floor_references(cfg, panel)
    measured = measured_training(
        work, rows, {"training": original_panel, "exercises": work / "exercise-panel.json"}
    )
    donors = [
        k for k, cs in measured.items() if all(c["strict_hold"] and loaded_regions(c) for c in cs.values())
    ]
    failed = [
        k
        for k, cs in measured.items()
        if all(not c["source_recovered"] and loaded_regions(c) for c in cs.values())
    ]
    span = np.ptp(probe.m.jnt_range[probe.m.dof_jntid[probe.dq]], axis=1)
    features = {k: initial_features(ref, span) for k, ref in refs.items()}
    pairs = {}
    for k in failed:
        candidates = [
            (float(np.linalg.norm(features[k] - features[j])), k, j)
            for j in donors
            if rows[k]["subject"] != rows[j]["subject"] and rows[k]["source"] != rows[j]["source"]
        ]
        if candidates:
            best = min(candidates)
            take = rows[k]["source"]
            pairs[take] = min(pairs.get(take, best), best)
    if not pairs:
        raise ValueError("No cross-person successful reference and failed starts")
    ck = work / "teacher/last.pt"
    actor = load_actor(ck, student=False)
    result = dict(
        teacher=digest(ck),
        panel=digest(work / "lying-training-panel.json"),
        split="train",
        seeds=SEEDS,
        delays_ms=DELAYS,
        fractions=FRACTIONS,
        donors=sorted(donors),
        unmeasured_training_keys=sorted(rows.keys() - measured.keys()),
        pairs=[],
    )
    for take, (distance, target_key, donor_key) in sorted(pairs.items()):
        target = refs[target_key]
        donor, yaw = align_reference(refs[donor_key], target)
        pair = dict(
            target=target_key,
            target_source=take,
            donor=donor_key,
            donor_subject=rows[donor_key]["subject"],
            donor_source=rows[donor_key]["source"],
            target_subject=rows[target_key]["subject"],
            distance=distance,
            donor_yaw_rad=yaw,
            variants=[],
        )
        full = final_pose_hold(donor)
        boundary = len(donor["future"])
        for fraction in FRACTIONS:
            ref, extra = starting_pose(probe, donor, target, fraction)
            trial = dict(fraction=fraction, excess_self_overlap_m=extra, cases=[])
            pair["variants"].append(trial)
            if extra > 0.001:
                continue
            trial.update(
                joints=ref["dof_pos"][0].tolist(),
                root=ref["root_quat_w"][0].tolist(),
                z=float(ref["root_pos_w"][0, 2]),
            )
            probe.reset_ref = ref
            for s in SEEDS:
                probe.seed = s
                if fraction == 1:
                    expected_start = StandingProbe.init(probe, target)
                    expected_state = np.r_[expected_start.qpos, expected_start.qvel]
                for delay in DELAYS:
                    outcome = measure_hold(probe, cfg, StandHandoff(actor, None, boundary), full, delay)
                    if fraction == 1:
                        np.testing.assert_array_equal(probe.actual_initial, expected_state)
                    trial["cases"].append(
                        dict(seed=s, delay_ms=delay, loaded=loaded_regions(outcome), **outcome)
                    )
        result["pairs"].append(pair)
        write(output.with_suffix(".partial.json"), result)
    write(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("work", "original-panel", "output"):
        parser.add_argument("--" + n, type=Path, required=True)
    run(**vars(parser.parse_args()))
