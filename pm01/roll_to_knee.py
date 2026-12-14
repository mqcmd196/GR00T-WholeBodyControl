"""Learn a physical preparation for an already verified kneeling SONIC command on training rolls."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings, simulate
from pm01.floor_approach_command import loaded_hold
from pm01.floor_policy_reflection import PolicyReflection
from pm01.floor_pose_transfer import align_reference
from pm01.floor_prefix_replay import initial_features
from pm01.floor_reference_phase import CommandProbe
from pm01.floor_stand_handoff import (
    HOLD_TICKS,
    StandHandoff,
    final_pose_hold,
    hold_metrics,
    measure_hold,
    strict_rise,
)
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.roll_righting_feedback import split_recordings, write_frozen

PREP = 75
BLEND = 10
GENERATIONS = 8
PAIRS = 6
CHECK = (7531001, 7531002)
ACTIVE = (
    "HIP_PITCH",
    "HIP_ROLL",
    "HIP_YAW",
    "KNEE_PITCH",
    "ANKLE_PITCH",
    "SHOULDER_PITCH",
    "SHOULDER_ROLL",
    "ELBOW_PITCH",
)
SHAPE = (2, 2 * len(ACTIVE))


def motion_targets(start, goal, offsets, lower, upper, steps=PREP):
    """Smooth bounded joint path with two intermediate poses and exact endpoint targets."""
    if steps < 4 or offsets.shape != (2, len(goal)) or lower.shape != goal.shape or np.any(lower >= upper):
        raise ValueError("Invalid preparation path")
    blend = np.array([1 / 3, 2 / 3])[:, None]
    mid = np.clip(start + blend * (goal - start) + offsets, lower, upper)
    points = np.vstack([np.clip(start, lower, upper), mid, np.clip(goal, lower, upper)])
    u = np.linspace(0, 3, steps)
    i = np.minimum(u.astype(int), 2)
    frac = (u - i)[:, None]
    return points[i] + (points[i + 1] - points[i]) * frac**2 * (3 - 2 * frac)


def donors_from_archive(rows, report):
    by = defaultdict(dict)
    for c in report["cases"]:
        if c["controller"] != "sonic" or c["start_frame"] != 0 or c["delay_ms"] != 0 or c["damping"] != "sdk":
            continue
        if c["seed"] in by[c["clip"]]:
            raise ValueError("Duplicate archived start")
        by[c["clip"]][c["seed"]] = c
    donors = {}
    for r in rows:
        k = r["key"]
        if r["split"] != "train" or "kneeling_stop" not in k:
            continue
        cases = by[k]
        if set(cases) != {0, 267803}:
            raise ValueError("Expected two archived training starts")
        if all(
            c["strict_hold"]
            and c["first_failure"] is None
            and c["upright_feet_only_ticks"] == HOLD_TICKS
            and any("KNEE" in body and load > 0 for body, load in c["early_peak_nonfoot_load_n"].items())
            for c in cases.values()
        ):
            donors[k] = r
    if not donors:
        raise ValueError("No verified training knee command")
    return donors, by


class KneeProbe(CommandProbe):
    def __init__(self, cfg):
        super().__init__(cfg)
        names = [n.split("_", 1)[1] for n in self.names]
        self.cols = [names.index(n + "_" + s) for n in ACTIVE for s in "LR"]
        self.mirror = PolicyReflection(self).matrix.numpy()
        self.limits = self.m.jnt_range[self.m.dof_jntid[self.dq]].T


class PrepareKnee(StandHandoff):
    def __init__(self, actor, end, native_end, goal, offsets, mode):
        super().__init__(actor, None, end)
        self.native = StandHandoff(actor, None, native_end)
        self.goal = goal
        self.offsets = offsets
        self.mode = mode
        self.applied = 0

    def at(self, obs, ref, t, data, sdk):
        if t == 0:
            delta = np.zeros((2, len(sdk.q)))
            delta[:, sdk.cols] = self.offsets
            if data.xmat[sdk.base, 7] < 0:
                delta = delta @ sdk.mirror
            self.targets = motion_targets(data.qpos[sdk.q], self.goal["dof_pos"][0], delta, *sdk.limits)
        self.observe_boundaries(t, data, sdk)
        if self.mode == "direct" or t >= PREP:
            return super().at(obs, ref, t, data, sdk)
        return self.prepare(obs, t, sdk)

    def observe_boundaries(self, t, data, sdk):
        if t == self.native.end:
            self.native.source_recovered = strict_rise(sdk)
            self.native.hold_xy = data.qpos[:2].copy()
        if t == PREP:
            span = sdk.limits[1] - sdk.limits[0]
            up_delta = data.xmat[sdk.base, 6:9] - rot(self.goal["root_quat_w"][0]).as_matrix()[2]
            self.entry = dict(
                height_m=float(data.xpos[sdk.base, 2]),
                up=float(data.xmat[sdk.base, 8]),
                height_error_m=float(abs(data.xpos[sdk.base, 2] - self.goal["root_pos_w"][0, 2])),
                tilt_vector_error=float(np.linalg.norm(up_delta)),
                joint_range_rmse=float(
                    np.sqrt(np.mean(((data.qpos[sdk.q] - self.goal["dof_pos"][0]) / span) ** 2))
                ),
                base_speed_m_s=float(np.linalg.norm(data.qvel[:3])),
                support=sorted(sdk.m.body(b).name for b in sdk.floor_bodies(data)),
            )

    def prepare(self, obs, t, sdk):
        desired = (
            torch.from_numpy(((self.targets[t] - sdk.offset) / sdk.scale).clip(-20, 20)).float().reshape(1, -1)
        )
        self.applied += 1
        if t >= PREP - BLEND:
            weight = (t - (PREP - BLEND) + 1) / BLEND
            return torch.lerp(desired, self.rise(obs), weight)
        return desired


def run_case(sdk, cfg, actor, native, goal, offsets, mode, seed, *, controller=PrepareKnee):
    n, m = len(native["future"]), len(goal["future"])
    end = PREP + m
    length = max(end, n) + HOLD_TICKS
    extended = final_pose_hold(native)
    while len(extended["future"]) < length:
        extended = final_pose_hold(extended)
    observation = final_pose_hold(goal)
    clock = np.clip(np.arange(length) - PREP, 0, len(observation["future"]) - 1)
    sdk.seed = seed
    sdk.reset_ref = native
    sdk.command = observation
    sdk.clock = clock
    c = controller(actor, end, n, goal, offsets, mode)
    out = simulate(sdk, cfg, c, extended, 0, steps=length, observe_after_failure=True)
    physical = hold_metrics(sdk, c, True)
    on_time = hold_metrics(sdk, c.native, True)
    # Keep original-clock errors even after the first tracking failure.
    tracked = out["first_failure"] is None or out["survival_s"] > (n + HOLD_TICKS) * 0.02 + 1e-8
    return dict(
        reset=hashlib.sha256(sdk.actual_initial.tobytes()).hexdigest(),
        handoff=c.entry,
        prep_ticks=c.applied,
        hold=physical,
        task_hold=loaded_hold(physical),
        on_original_clock=on_time,
        native_hold=bool(tracked and loaded_hold(on_time)),
        survival_s=out["survival_s"],
        first_failure=out["first_failure"],
    )


def rank(cases):
    costs = [
        x["handoff"]["tilt_vector_error"]
        + x["handoff"]["height_error_m"] / 0.65
        + x["handoff"]["joint_range_rmse"]
        + 0.1 * x["handoff"]["base_speed_m_s"]
        for x in cases
    ]
    return (
        sum(x["task_hold"] for x in cases),
        sum(x["hold"]["source_recovered"] for x in cases),
        sum(x["hold"]["upright_feet_only_ticks"] for x in cases),
        -float(np.mean(costs)),
    )


def decision(results, reserved):
    gained = []
    lost = []
    for k, row in results.items():
        cs = row["cases"]
        if len(cs) != len(CHECK) or {c["seed"] for c in cs} != set(CHECK):
            raise ValueError("Missing start")
        if any(len({c[m]["reset"] for m in ("direct", "straight", "learned")}) != 1 for c in cs):
            raise ValueError("Unpaired reset")
        if all(c["learned"]["task_hold"] for c in cs) and all(
            not all(c[m]["task_hold"] for c in cs) for m in ("direct", "straight")
        ):
            gained.append(k)
        lost.extend(
            [k, c["seed"]]
            for c in cs
            if not c["learned"]["task_hold"] and (c["direct"]["task_hold"] or c["straight"]["task_hold"])
        )
    people = sorted({results[k]["subject"] for k in gained})
    return dict(
        gains=gained, people=people, lost=lost, eligible=len(people) >= 2 and reserved in people and not lost
    )


@torch.inference_mode()
def train(roll_panel, knee_panel, archive, checkpoint, output):
    torch.set_num_threads(1)
    rolls = read(roll_panel)["motions"]
    fit, reserved = split_recordings(rolls)
    report = read(archive)
    if report["split"] != "train" or report["plan"] != digest(knee_panel) or report["sonic"] != digest(checkpoint):
        raise ValueError("Training controls do not match the frozen student or references")
    donors, historical = donors_from_archive(read(knee_panel)["motions"], report)
    cfg = settings()
    sdk = KneeProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    refs = load_floor_references(cfg, rolls + list(donors.values()))
    spans = sdk.limits[1] - sdk.limits[0]
    features = {k: initial_features(v, spans) for k, v in refs.items()}
    assigned = {
        r["key"]: min(
            (float(np.linalg.norm(features[r["key"]] - features[k])), k)
            for k, z in donors.items()
            if r["subject"] != z["subject"] and r["source"] != z["source"]
        )[1]
        for r in rolls
    }
    protocol = dict(
        rolls=digest(roll_panel),
        knees=digest(knee_panel),
        archive=digest(archive),
        checkpoint=digest(checkpoint),
        fit=fit,
        reserved=reserved,
        assigned=assigned,
        donors=sorted(donors),
        steps=PREP,
        hold=HOLD_TICKS,
        checks=list(CHECK),
        pairs=PAIRS,
        generations=GENERATIONS,
        delay_ms=0,
        split="train",
        independent_test_used=False,
    )
    plan = output / "plan.json"
    write_frozen(plan, protocol)
    ph = digest(plan)
    actor = load_actor(checkpoint)
    positive = output / "knee-controls.json"
    if not positive.exists():
        controls = {}
        for k in sorted(donors):
            ref = refs[k]
            n = len(ref["future"])
            full = final_pose_hold(ref)
            sdk.command = full
            sdk.clock = np.arange(len(full["future"]))
            sdk.reset_ref = ref
            controls[k] = []
            for seed, old in sorted(historical[k].items()):
                sdk.seed = seed
                c = measure_hold(sdk, cfg, StandHandoff(actor, None, n), full, 0)
                if any(c[x] != old[x] for x in c) or not c["strict_hold"]:
                    raise ValueError("Archived knee control did not reproduce: " + k)
                controls[k].append(dict(seed=seed, case=c))
        write(positive, dict(plan=ph, cases=controls))
    if read(positive)["plan"] != ph:
        raise ValueError("Stale knee controls")
    goals = {k: align_reference(refs[j], refs[k])[0] for k, j in assigned.items()}
    zero = np.zeros(SHAPE)

    def evaluate(k, w, mode, seed):
        return run_case(sdk, cfg, actor, refs[k], goals[k], w, mode, seed)

    base = output / "fit-baseline.json"
    if not base.exists():
        write(base, dict(plan=ph, cases=[evaluate(k, zero, "straight", 0) for k in fit]))
    baseline = read(base)
    if baseline["plan"] != ph:
        raise ValueError("Stale baseline")
    best = zero.copy()
    center = best.copy()
    sigma = np.full(SHAPE, 0.55)
    score = rank(baseline["cases"])
    for i in range(1, GENERATIONS + 1):
        path = output / f"generation-{i:02d}.json"
        if not path.exists():
            noise = np.random.default_rng(7531100 + i).normal(size=(PAIRS, *SHAPE))
            trials = []
            for w in np.clip(center + sigma * np.concatenate((noise, -noise)), -1.0, 1.0):
                cases = [evaluate(k, w, "learned", 0) for k in fit]
                if any(c["reset"] != b["reset"] for c, b in zip(cases, baseline["cases"], strict=True)):
                    raise ValueError("Unpaired fit starts")
                trials.append(dict(weights=w.tolist(), rank=rank(cases), cases=cases))
            elite = sorted(trials, key=lambda t: t["rank"], reverse=True)[:3]
            if tuple(elite[0]["rank"]) > score:
                best = np.asarray(elite[0]["weights"])
                score = tuple(elite[0]["rank"])
            x = np.asarray([t["weights"] for t in elite])
            center = 0.3 * center + 0.7 * x.mean(0)
            sigma = np.clip(0.3 * sigma + 0.7 * x.std(0), 0.1, 0.8)
            write(
                path,
                dict(
                    plan=ph,
                    index=i,
                    trials=trials,
                    best=best.tolist(),
                    score=score,
                    center=center.tolist(),
                    sigma=sigma.tolist(),
                ),
            )
        stage = read(path)
        if stage["plan"] != ph or stage["index"] != i:
            raise ValueError("Stale generation")
        best = np.array(stage["best"])
        score = tuple(stage["score"])
        center = np.array(stage["center"])
        sigma = np.array(stage["sigma"])
    lock = output / "selected.json"
    write_frozen(lock, dict(plan=ph, generation=digest(path), weights=best.tolist(), rank=list(score)))
    results = {}
    for r in rolls:
        k = r["key"]
        path = output / k / "case.json"
        if not path.exists():
            cases = []
            for seed in CHECK:
                c = {
                    m: evaluate(k, best if m == "learned" else zero, m, seed)
                    for m in ("direct", "straight", "learned")
                }
                cases.append(dict(seed=seed, **c))
            write(
                path,
                dict(
                    selected=digest(lock), subject=r["subject"], source=r["source"], donor=assigned[k], cases=cases
                ),
            )
        results[k] = read(path)
        if results[k]["selected"] != digest(lock):
            raise ValueError("Scoring weights changed")
        write(output / "partial.json", dict(selected=digest(lock), results=results))
    write(
        output / "audit.json",
        dict(
            plan=ph,
            selected=digest(lock),
            partial=digest(output / "partial.json"),
            gate=decision(results, reserved),
            initial_rank=rank(baseline["cases"]),
            final_rank=list(score),
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("roll-panel", "knee-panel", "archive", "checkpoint", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    train(**vars(p.parse_args()))
