"""Request a witnessed rise from the robot's current stationary floor pose in SDK simulation."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.direct_teacher_observations import root_trajectory_features
from pm01.evaluate import rot, settings
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions, measured_support, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class MeasuredStart(StandingProbe):
    def init(self, commanded):
        # The chosen rise supplies the command. Only the measured starting pose initializes physics.
        data = super().init(self.physical_start)
        if self.expected is not None and not np.array_equal(data.qpos, self.expected):
            raise ValueError("Physical start changed with the command")
        if np.any(data.qvel):
            raise ValueError("Expected a stationary floor start")
        return data


def witnessed_bank(train, trained, seeds):
    expected = {(s, g, ms) for s in seeds for g in ("sdk", "nominal") for ms in (0, 20, 40)}
    if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct seeds for at least two stationary starts")
    donors = []
    for motion in trained:
        rows = [r for r in train["cases"] if r["clip"] == motion["key"] and r["controller"] == "teacher"]
        if len(rows) != len(expected) or {(r["seed"], r["damping"], r["delay_ms"]) for r in rows} != expected:
            raise ValueError(f"Incomplete training trials for {motion['key']}")
        if all(r["strict_hold"] and loaded_regions(r) for r in rows):
            donors.append(motion)
    if len({motion["source"] for motion in donors}) < 2:
        raise ValueError("Expected witnessed rises on at least two training recordings")
    return donors


def align_command(ref, base, attitude):
    """Align yaw and XY translation. Preserve height, tilt, timing and joint trajectories."""
    delta = (attitude * rot(ref["root_quat_w"][0]).inv()).as_quat()
    if np.linalg.norm(delta[2:]) < 1e-8:
        raise ValueError("Floor heading is ambiguous")
    yaw = rot(np.array([delta[3], 0., 0., delta[2]]))
    origin = np.r_[ref["root_pos_w"][0, :2], 0.]
    start = np.r_[base[:2], 0.]
    out = ref.copy()
    for key in ("root_pos_w", "body_pos_w"):
        a = ref[key]
        out[key] = (yaw.apply((a - origin).reshape(-1, 3)).reshape(a.shape) + start).astype(a.dtype)
    for key in ("body_lin_vel_w", "body_ang_vel_w"):
        a = ref[key]
        out[key] = yaw.apply(a.reshape(-1, 3)).reshape(a.shape).astype(a.dtype)
    for key in ("root_quat_w", "body_quat_w"):
        a = ref[key]
        out[key] = (yaw * rot(a.reshape(-1, 4))).as_quat(scalar_first=True).reshape(a.shape).astype(a.dtype)
    future = out["future"]
    out["root_features"] = root_trajectory_features(
        torch.from_numpy(out["root_pos_w"][future]), torch.from_numpy(out["root_quat_w"][future])
    ).flatten(1).numpy()
    return final_pose_hold(out)


def pose_distance(ref, sdk, data, ranges):
    delta_q = (ref["dof_pos"][0] - data.qpos[sdk.q]) / ranges
    down = np.array([0., 0., -1.])
    gravity = rot(ref["root_quat_w"][0]).inv().apply(down) - rot(data.xquat[sdk.base]).inv().apply(down)
    height = ref["root_pos_w"][0, 2] - data.xpos[sdk.base, 2]
    return float(np.mean(delta_q ** 2) + np.mean(gravity ** 2) + height ** 2)


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(1)
    panel, train = read(args.panel), read(args.training_report)
    if train["split"] != "train" or train["teacher"] != digest(args.teacher) or train["plan"] != digest(args.panel):
        raise ValueError("Training evaluation must use this panel and teacher")
    if train["start_frames"] != [0] or train["hold_ticks"] != 100:
        raise ValueError("Expected frame-zero trials with the full two-second hold")
    trained = read(args.training_panel)["motions"]
    catalog = {r["key"]: r for r in panel["motions"] if r["split"] == "train"}
    for r in trained:
        original = catalog[r["key"]]
        if any(original[k] != r[k] for k in ("split", "source", "frames", "sha256", "subject")):
            raise ValueError("Training window does not match its verified source")
    # Validate physical hold receipts before using training successes as command references.
    measured_support(train, panel, "teacher", trained)
    donors = witnessed_bank(train, trained, args.seeds)
    seen = {r["source"] for r in trained}
    outside = {source_interval(r): r for r in catalog.values() if r["source"] not in seen}
    if not outside:
        raise ValueError("No unused training recordings available")
    cfg = settings()
    sdk = MeasuredStart(cfg)
    actor = load_actor(args.teacher, student=False)
    bank = load_floor_references(cfg, donors)
    starts = load_floor_references(cfg, list(outside.values()))
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
                           ).joint_override_converter_param.damping_clamp
    ranges = np.ptp(sdk.m.jnt_range[sdk.m.dof_jntid[sdk.dq]], axis=1)
    if not np.isfinite(ranges).all() or min(ranges) <= 0:
        raise ValueError("Expected an ordered, finite joint range for each motor")
    cases = []
    for key, start in starts.items():
        sdk.physical_start = start
        for seed in args.seeds:
            sdk.seed, sdk.expected = seed, None
            data = sdk.init(sdk.physical_start)
            sdk.expected = data.qpos.copy()
            distances = {k: pose_distance(ref, sdk, data, ranges) for k, ref in bank.items()}
            chosen = min(bank, key=lambda k: (distances[k], k))
            plan = align_command(bank[chosen], data.xpos[sdk.base], rot(data.xquat[sdk.base]))
            boundary = len(bank[chosen]["future"])
            for damping in ("sdk", "nominal"):
                sdk.kd = nominal.clip(*clamp) if damping == "sdk" else nominal
                for delay in (0, 20, 40):
                    metrics = measure_hold(sdk, cfg, StandHandoff(actor, None, boundary), plan, delay)
                    cases.append(dict(clip=key, seed=seed, start_frame=0, controller="teacher", damping=damping,
                                      delay_ms=delay, donor=chosen, match_cost=distances[chosen], **metrics))
    original = [r for r in train["cases"] if r["clip"] in starts and r["controller"] == "teacher"]
    def condition(row):
        return row["clip"], row["seed"], row["damping"], row["delay_ms"]
    baseline = {condition(row): row for row in original}
    if len(cases) != len(original) or set(map(condition, cases)) != baseline.keys():
        raise ValueError("Missing matched control conditions")
    gained = [r for r in cases if r["strict_hold"] and loaded_regions(r)
              and not (baseline[condition(r)]["strict_hold"] and loaded_regions(baseline[condition(r)]))]
    sources = sorted({catalog[r["clip"]]["source"] for r in gained})
    delays = sorted({r["delay_ms"] for r in gained})
    result = measured_support(dict(cases=cases), panel, "teacher", trained)
    parent = measured_support(dict(cases=original), panel, "teacher", trained)
    write(args.output, dict(teacher=digest(args.teacher), training_report=digest(args.training_report),
                            panel=digest(args.panel), training_panel=digest(args.training_panel),
                            donors=sorted(bank), cases=cases, result=result, baseline=parent, gained_sources=sources,
                            gained_delays=delays, independent_test_used=False, passed=(
                                len(sources) >= 2 and len(delays) >= 2 and result["loaded_holds"] >= parent["loaded_holds"]
                            )))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "panel", "training-panel", "training-report", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    evaluate(parser.parse_args())
