"""Fit a shared, contact-conditioned correction to the direct teacher on training rolls in MuJoCo."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_approach_command import loaded_hold
from pm01.floor_policy_reflection import PolicyReflection
from pm01.floor_pose_transfer import PoseProbe
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, hold_metrics
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

JOINTS = ("HIP_PITCH", "HIP_ROLL", "KNEE_PITCH", "ANKLE_PITCH", "SHOULDER_PITCH", "SHOULDER_ROLL", "ELBOW_PITCH")
SHAPE = (len(JOINTS), 6)
BOUND = 0.65
GENERATIONS = 12
PAIRS = 8
CHECK_SEEDS = (7521001, 7521002)


def split_recordings(rows):
    by_person = defaultdict(list)
    for r in rows:
        if (
            r["split"] != "train"
            or r["family"] != "floor"
            or not r["source"].endswith("__" + r["subject"] + ".csv")
        ):
            raise ValueError("Expected identified training floor sources")
        by_person[r["subject"]].append(r)
    if len(by_person) < 3 or len({r["source"] for r in rows}) != len(rows):
        raise ValueError("Need distinct source recordings and separate people")
    people = sorted(by_person)
    return [min(by_person[p], key=lambda r: r["key"])["key"] for p in people[:-1]], people[-1]


def response(weights, up, forces):
    """Shared bilateral joint angles from body tilt and measured left/right arm and foot loads."""
    arms = np.minimum(forces[:2], 1)
    feet = np.minimum(forces[2:].sum(), 1)
    even = weights[:, :4] @ [1, up[0], min(1, arms.sum()), feet]
    odd = weights[:, 4:] @ [up[1], arms[0] - arms[1]]
    return BOUND * np.tanh(np.stack([even + odd, even - odd], axis=1))


def ground_loads(sdk, data):
    force = np.zeros(4)
    wrench = np.empty(6)
    for i, c in enumerate(data.contact):
        if sdk.floor not in c.geom or c.dist > 0 or c.efc_address < 0:
            continue
        g = c.geom2 if c.geom1 == sdk.floor else c.geom1
        col = sdk.load_group[g]
        if col >= 0:
            mujoco.mj_contactForce(sdk.m, data, i, wrench)
            force[col] += max(0.0, wrench[0]) * abs(c.frame[2])
    return force / sdk.weight_n


class RollProbe(PoseProbe):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.load_group = np.full(self.m.ngeom, -1)
        for g, b in enumerate(self.m.geom_bodyid):
            name = self.m.body(b).name
            if name.startswith(("LINK_SHOULDER_", "LINK_ELBOW_")):
                self.load_group[g] = int(name.endswith("_R"))
            elif b in self.feet:
                self.load_group[g] = 2 + int(name.endswith("_R"))
        names = [n.split("_", 1)[1] for n in self.names]
        self.cols = np.array([[names.index(j + "_" + side) for side in "LR"] for j in JOINTS])
        mirror = PolicyReflection(self).matrix.numpy()
        self.signs = np.ones_like(self.cols, dtype=float)
        self.signs[:, 1] = mirror[self.cols[:, 0], self.cols[:, 1]]
        if not np.all(np.abs(self.signs) == 1):
            raise ValueError("SDK left/right joint reflection is undefined")
        self.limits = self.m.jnt_range[self.m.dof_jntid[self.dq]].T


class Righting(StandHandoff):
    def __init__(self, teacher, boundary, weights):
        super().__init__(teacher, None, boundary)
        self.weights = weights
        self.delta = np.zeros((len(JOINTS), 2))
        self.trace = []
        self.peak = 0.0
        self.ticks = 0

    def at(self, obs, ref, t, data, sdk):
        raw = super().at(obs, ref, t, data, sdk)
        if t >= self.end:
            return raw
        up = data.xmat[sdk.base, 6:9]
        z = float(data.xpos[sdk.base, 2])
        forces = ground_loads(sdk, data)
        self.trace.append((z, up[2], *forces))
        desired = response(self.weights, up, forces) * sdk.signs * np.clip((0.70 - z) / 0.15, 0, 1)
        self.delta += np.clip(desired - self.delta, -0.08, 0.08)
        # Give the unchanged teacher the final command and all 100 hold ticks.
        correction = self.delta * np.clip((self.end - 1 - t) / 10, 0, 1)
        base = sdk.offset + sdk.scale * raw.flatten().numpy().clip(-20, 20)
        q = base[sdk.cols]
        correction = (
            np.clip(q + correction, np.minimum(q, sdk.limits[0, sdk.cols]), np.maximum(q, sdk.limits[1, sdk.cols]))
            - q
        )
        if not np.any(correction):
            return raw
        out = raw.clone()
        # Reuse the drive's action limit when converting the joint target back to actor units.
        out.reshape(-1)[sdk.cols] = torch.as_tensor(
            ((q + correction - sdk.offset[sdk.cols]) / sdk.scale[sdk.cols]).clip(-20, 20), dtype=raw.dtype
        )
        applied = (out.flatten().numpy().clip(-20, 20) - raw.flatten().numpy().clip(-20, 20)) * sdk.scale
        self.peak = max(self.peak, float(np.abs(applied).max()))
        self.ticks += int(np.any(applied))
        return out


def stages(trace):
    a = np.asarray(trace)
    height, up = a[:, :2].T
    arm = a[:, 2:4].sum(1)
    feet = a[:, 4:6].sum(1)
    # A high pelvis while airborne or lying sideways cannot earn the full stage score.
    q = np.clip(height / 0.65, 0, 1) * np.clip((up + 1) / 2, 0, 1) * (0.25 + 0.75 * np.clip(feet, 0, 1))
    n = min(10, len(q))
    return dict(
        terminal_quality=float(q[-25:].mean()),
        best_quality=float(np.convolve(q, np.ones(n) / n, "valid").max()),
        terminal_height_m=float(height[-25:].mean()),
        terminal_up=float(up[-25:].mean()),
        terminal_foot_load_bw=float(feet[-25:].mean()),
        terminal_arm_load_bw=float(arm[-25:].mean()),
        arm_loaded_ticks=int(np.sum(arm >= 0.1)),
        foot_loaded_ticks=int(np.sum(feet >= 0.1)),
    )


def rollout(sdk, cfg, actor, full, weights, seed):
    sdk.seed = seed
    control = Righting(actor, len(full["future"]) - 100, weights)
    out = simulate(sdk, cfg, control, full, 0, observe_after_failure=True)
    hold = hold_metrics(sdk, control, True)
    return dict(
        task_hold=loaded_hold(hold),
        native_hold=loaded_hold(hold) and out["completed"],
        source_recovered=hold["source_recovered"],
        hold=hold,
        survival_s=out["survival_s"],
        first_failure=out["first_failure"],
        loaded=loaded_regions(hold),
        stages=stages(control.trace),
        applied_ticks=control.ticks,
        peak_rad=control.peak,
        reset=hashlib.sha256(sdk.actual_initial.tobytes()).hexdigest(),
    )


def rank(cases):
    quality = [c["stages"]["terminal_quality"] for c in cases]
    return (
        sum(c["task_hold"] for c in cases),
        sum(c["source_recovered"] for c in cases),
        float(
            0.7 * np.mean(quality)
            + 0.2 * np.min(quality)
            + 0.1 * np.mean([c["stages"]["best_quality"] for c in cases])
        ),
    )


def gate(checks, reserved):
    gains = []
    losses = []
    for k, r in checks.items():
        cs = r["cases"]
        if len(cs) != len(CHECK_SEEDS) or {c["seed"] for c in cs} != set(CHECK_SEEDS):
            raise ValueError("Missing paired training starts")
        if any(c["baseline"]["reset"] != c["candidate"]["reset"] for c in cs):
            raise ValueError("Unpaired reset")
        if all(c["candidate"]["task_hold"] for c in cs) and not all(c["baseline"]["task_hold"] for c in cs):
            gains.append(k)
        losses.extend((k, c["seed"]) for c in cs if c["baseline"]["task_hold"] and not c["candidate"]["task_hold"])
    people = sorted({checks[k]["subject"] for k in gains})
    return dict(
        gains=gains, people=people, lost=losses, eligible=len(people) >= 2 and reserved in people and not losses
    )


def write_frozen(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        write(path, data)


@torch.inference_mode()
def run(work, panel, output):
    torch.set_num_threads(1)
    rows = read(panel)["motions"]
    fit, reserved = split_recordings(rows)
    ck = work / "teacher/update-2400.pt"
    protocol = dict(
        panel=digest(panel),
        teacher=digest(ck),
        fit_keys=fit,
        reserved_subject=reserved,
        targets=[r["key"] for r in rows],
        shape=list(SHAPE),
        generations=GENERATIONS,
        pairs=PAIRS,
        fit_seed=0,
        check_seeds=list(CHECK_SEEDS),
        delay_ms=0,
        split="train",
        hold_ticks=100,
        bound_rad=BOUND,
        independent_test_used=False,
    )
    path = output / "plan.json"
    write_frozen(path, protocol)
    ph = digest(path)
    cfg = settings()
    sdk = RollProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    actor = load_actor(ck, student=False)
    refs = {k: final_pose_hold(ref) for k, ref in load_floor_references(cfg, rows).items()}
    zero = np.zeros(SHAPE)
    mean = zero.copy()
    sigma = np.full(SHAPE, 0.70)
    best = zero.copy()
    path = output / "fit-baseline.json"
    if not path.exists():
        write(path, dict(plan=ph, cases=[rollout(sdk, cfg, actor, refs[k], zero, 0) for k in fit]))
    baseline = read(path)
    if baseline["plan"] != ph:
        raise ValueError("Stale fit baseline")
    best_rank = rank(baseline["cases"])
    for g in range(GENERATIONS):
        path = output / f"generation-{g + 1:02d}.json"
        if not path.exists():
            rng = np.random.default_rng(7521100 + g)
            noise = rng.normal(size=(PAIRS, *SHAPE))
            population = np.clip(mean + sigma * np.concatenate((noise, -noise)), -3, 3)
            trials = []
            for x in population:
                cases = [rollout(sdk, cfg, actor, refs[k], x, 0) for k in fit]
                if any(c["reset"] != b["reset"] for c, b in zip(cases, baseline["cases"], strict=True)):
                    raise ValueError("Search starts drifted")
                trials.append(dict(weights=x.tolist(), rank=rank(cases), cases=cases))
            elite = sorted(trials, key=lambda t: t["rank"], reverse=True)[:4]
            if tuple(elite[0]["rank"]) > best_rank:
                best = np.asarray(elite[0]["weights"])
                best_rank = tuple(elite[0]["rank"])
            weights = np.array([t["weights"] for t in elite])
            mean = 0.3 * mean + 0.7 * weights.mean(0)
            sigma = np.clip(0.3 * sigma + 0.7 * weights.std(0), 0.12, 1.0)
            write(
                path,
                dict(
                    plan=ph,
                    generation=g + 1,
                    trials=trials,
                    best=best.tolist(),
                    best_rank=best_rank,
                    mean=mean.tolist(),
                    sigma=sigma.tolist(),
                ),
            )
        rec = read(path)
        if rec["plan"] != ph or rec["generation"] != g + 1:
            raise ValueError("Stale search generation")
        best = np.array(rec["best"])
        best_rank = tuple(rec["best_rank"])
        mean = np.array(rec["mean"])
        sigma = np.array(rec["sigma"])
    lock = output / "selected.json"
    choice = dict(plan=ph, final_generation=digest(path), weights=best.tolist(), fit_rank=list(best_rank))
    write_frozen(lock, choice)
    checks = {}
    for row in rows:
        k = row["key"]
        path = output / k / "case.json"
        if not path.exists():
            cases = []
            for seed in CHECK_SEEDS:
                b = rollout(sdk, cfg, actor, refs[k], zero, seed)
                c = rollout(sdk, cfg, actor, refs[k], best, seed)
                cases.append(dict(seed=seed, baseline=b, candidate=c))
            write(path, dict(selected=digest(lock), subject=row["subject"], source=row["source"], cases=cases))
        checks[k] = read(path)
        if checks[k]["selected"] != digest(lock):
            raise ValueError("Scoring weights changed")
        write(output / "partial.json", dict(selected=digest(lock), results=checks))
    write(
        output / "audit.json",
        dict(
            plan=ph,
            selected=digest(lock),
            partial=digest(output / "partial.json"),
            gate=gate(checks, reserved),
            fit_rank=best_rank,
            initial_rank=rank(baseline["cases"]),
            split="train",
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "panel", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
