"""Search contact transitions on training rolls and replay selected commands through knee SONIC."""

import argparse
from collections import deque
from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings
from pm01.floor_pose_transfer import align_reference
from pm01.floor_prefix_replay import initial_features
from pm01.floor_stand_handoff import StandHandoff
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance
from pm01.roll_righting_feedback import split_recordings, write_frozen
from pm01.roll_to_knee import CHECK, PREP, KneeProbe, PrepareKnee, rank, run_case

DEPTH, WIDTH, CHILDREN = 5, 8, 16
TICKS = PREP // DEPTH


def segment(start, end):
    u = (np.arange(1, TICKS + 1) / TICKS)[:, None]
    return start + (end - start) * (u * u * (3 - 2 * u))


def joint_endpoint(sdk, goal, residual, reflected):
    delta = residual @ sdk.mirror if reflected else residual
    return np.clip(goal + delta, *sdk.limits)


def motor_action(sdk, target):
    return np.asarray(((target - sdk.offset) / sdk.scale).clip(-20, 20), np.float32)


def state_digest(data):
    return sha256(np.concatenate((data.qpos, data.qvel)).tobytes()).hexdigest()


class MotorPath(PrepareKnee):
    def at(self, obs, ref, t, data, sdk):
        if t == 0:
            start = data.qpos[sdk.q].copy()
            reflected = data.xmat[sdk.base, 7] < 0
            points = [joint_endpoint(sdk, self.goal["dof_pos"][0], r, reflected) for r in self.offsets]
            self.targets = np.concatenate(
                [segment(a, b) for a, b in zip([start, *points[:-1]], points, strict=True)]
            )
        self.observe_boundaries(t, data, sdk)
        if t == PREP:
            self.entry.update(state_sha256=state_digest(data), ground_loads_bw=support(sdk, data))
        if t >= PREP:
            return StandHandoff.at(self, obs, ref, t, data, sdk)
        self.applied += 1
        return torch.from_numpy(motor_action(sdk, self.targets[t])).reshape(1, -1)


def contact_region(name):
    if "KNEE" in name:
        return "knee"
    if "ELBOW" in name or "SHOULDER" in name:
        return "arm"
    if "HIP" in name or "ANKLE" in name:
        return "leg"
    return "trunk"


def support(sdk, data):
    # Count floor normal forces, excluding contacts between the robot's links.
    loads = {g: 0.0 for g in ("knee", "arm", "leg", "trunk", "foot")}
    wrench = np.empty(6)
    for i, c in enumerate(data.contact):
        if sdk.floor not in c.geom or c.dist > 0 or c.efc_address < 0:
            continue
        geom = c.geom2 if c.geom1 == sdk.floor else c.geom1
        body = sdk.m.geom_bodyid[geom]
        group = "foot" if body in sdk.feet else contact_region(sdk.m.body(body).name)
        mujoco.mj_contactForce(sdk.m, data, i, wrench)
        loads[group] += max(0.0, wrench[0]) * abs(c.frame[2]) / sdk.weight_n
    return loads


def state_key(sdk, data, goal):
    loads = support(sdk, data)
    height = float(data.xpos[sdk.base, 2])
    up = data.xmat[sdk.base, 6:9]
    tilt_error = np.linalg.norm(up - rot(goal["root_quat_w"][0]).as_matrix()[2])
    height_error = abs(height - goal["root_pos_w"][0, 2])
    joint_error = np.linalg.norm((data.qpos[sdk.q] - goal["dof_pos"][0]) / np.ptp(sdk.limits, axis=0)) / np.sqrt(
        len(sdk.q)
    )
    cost = tilt_error + height_error / 0.65 + joint_error + 0.10 * np.linalg.norm(data.qvel[:3])
    # Preserve alternative grounded routes even when they temporarily increase the pose error.
    signature = (tuple(g for g, load in loads.items() if load >= 0.10), int(np.floor(2 * up[2])))
    return float(cost), signature, loads


@dataclass
class Branch:
    data: object
    target: np.ndarray
    offsets: list
    cost: float
    signature: tuple


def frontier(branches):
    ordered = sorted(branches, key=lambda item: item.cost)
    distinct, rest, seen = [], [], set()
    for branch in ordered:
        if branch.signature in seen:
            rest.append(branch)
        else:
            distinct.append(branch)
            seen.add(branch.signature)
    return (distinct + rest)[:WIDTH]


def grow(sdk, cfg, actor, native, goal, seed, path):
    sdk.reset_ref = native
    sdk.seed = 0
    start = sdk.init(native)
    reflected = start.xmat[sdk.base, 7] < 0
    parents = [Branch(start, start.qpos[sdk.q].copy(), [], 0, ())]
    rng = np.random.default_rng(seed)
    trace = []
    for level in range(DEPTH):
        branches = []
        for parent in parents:
            last = parent.offsets[-1] if parent.offsets else np.zeros(len(sdk.q))
            span = np.ptp(sdk.limits, axis=0)
            for j in range(CHILDREN):
                # Include both a move to the requested knee posture and a hold of the previous target.
                if j == 0:
                    residual = np.zeros_like(last)
                elif j == 1:
                    residual = last.copy()
                else:
                    residual = np.zeros_like(last)
                    residual[sdk.cols] = rng.normal(size=len(sdk.cols)) * span[sdk.cols] * 0.30
                    if j % 2:
                        residual = last + 0.55 * residual
                target = joint_endpoint(sdk, goal["dof_pos"][0], residual, reflected)
                data = copy(parent.data)
                for q in segment(parent.target, target):
                    advance(sdk, data, motor_action(sdk, q), deque())
                cost, signature, _ = state_key(sdk, data, goal)
                branches.append(Branch(data, target, [*parent.offsets, residual], cost, signature))
        parents = frontier(branches)
        trace.append(
            dict(
                depth=level + 1,
                branches=len(branches),
                support_bins=len({b.signature for b in branches}),
                best_pose_cost=min(b.cost for b in parents),
            )
        )
        write(path / "progress.json", trace)
    finalists = []
    for b in parents:
        offsets = np.array(b.offsets)
        c = run_case(sdk, cfg, actor, native, goal, offsets, "search", 0, controller=MotorPath)
        # Replay from the real start with the policy history and instrumented simulator.
        if c["handoff"]["state_sha256"] != state_digest(b.data) or c["handoff"]["ground_loads_bw"] != support(
            sdk, b.data
        ):
            raise RuntimeError("Branched physical prediction differs from intact SDK replay")
        finalists.append(dict(offsets=offsets.tolist(), rank=rank([c]), case=c, loads=support(sdk, b.data)))
    best = max(range(len(finalists)), key=lambda i: finalists[i]["rank"])
    return dict(trace=trace, finalists=finalists, selected=best)


@torch.inference_mode()
def run(parent, roll_panel, knee_panel, checkpoint, output):
    torch.set_num_threads(1)
    old = read(parent / "plan.json")
    original = read(parent / "audit.json")
    for name in ("plan", "selected", "partial"):
        if digest(parent / (name + ".json")) != original[name]:
            raise ValueError(f"Changed baseline evidence {name}")
    if (
        digest(roll_panel) != old["rolls"]
        or digest(knee_panel) != old["knees"]
        or digest(checkpoint) != old["checkpoint"]
    ):
        raise ValueError("Roll or knee source changed")
    rows = read(roll_panel)["motions"]
    fit, reserved = split_recordings(rows)
    if fit != old["fit"] or reserved != old["reserved"] or old["delay_ms"] != 0:
        raise ValueError("Unexpected rollout split or delay")
    knees = [r for r in read(knee_panel)["motions"] if r["key"] in old["donors"] and r["split"] == "train"]
    if len(knees) != len(old["donors"]):
        raise ValueError("Missing knee donors")
    cfg = settings()
    sdk = KneeProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    refs = load_floor_references(cfg, rows + knees)
    actor = load_actor(checkpoint)
    goals = {k: align_reference(refs[donor], refs[k])[0] for k, donor in old["assigned"].items()}
    features = {k: initial_features(refs[k], np.ptp(sdk.limits, axis=0)) for k in goals}
    route = {k: min(fit, key=lambda j: (np.linalg.norm(features[k] - features[j]), j)) for k in goals}
    plan = dict(
        parent=digest(parent / "audit.json"),
        checkpoint=digest(checkpoint),
        fit=fit,
        reserved=reserved,
        route=route,
        checks=list(CHECK),
        depth=DEPTH,
        width=WIDTH,
        children=CHILDREN,
        ticks=TICKS,
        delay_ms=0,
        split="train",
    )
    write_frozen(output / "plan.json", plan)
    plan_hash = digest(output / "plan.json")
    bank = {}
    for i, k in enumerate(fit):
        dest = output / k / "search.json"
        if not dest.exists():
            result = grow(sdk, cfg, actor, refs[k], goals[k], 7541200 + i, dest.parent)
            write(dest, dict(plan=plan_hash, **result))
        result = read(dest)
        if result["plan"] != plan_hash:
            raise ValueError("Stale training search")
        bank[k] = result["finalists"][result["selected"]]["offsets"]
    write_frozen(
        output / "selected.json",
        dict(plan=plan_hash, sources={k: digest(output / k / "search.json") for k in fit}, bank=bank),
    )
    selected = digest(output / "selected.json")
    baseline = read(parent / "partial.json")["results"]
    weights = np.array(read(parent / "selected.json")["weights"])
    results = {}
    for row in rows:
        k = row["key"]
        p = output / k / "score.json"
        if not p.exists():
            cases = []
            for entry in baseline[k]["cases"]:
                seed = entry["seed"]
                control = run_case(sdk, cfg, actor, refs[k], goals[k], weights, "learned", seed)
                if control != entry["learned"]:
                    raise ValueError("Previous physical control did not reproduce")
                x = run_case(
                    sdk,
                    cfg,
                    actor,
                    refs[k],
                    goals[k],
                    np.asarray(bank[route[k]]),
                    "search",
                    seed,
                    controller=MotorPath,
                )
                if x["reset"] != control["reset"]:
                    raise ValueError("Unpaired scoring reset")
                cases.append(dict(seed=seed, search=x, previous=control))
            write(p, dict(selected=selected, subject=row["subject"], route=route[k], cases=cases))
        results[k] = read(p)
        if results[k]["selected"] != selected:
            raise ValueError("Stale scoring result")
    gains, losses = [], []
    for k, row in results.items():
        cases = row["cases"]
        if {c["seed"] for c in cases} != set(CHECK) or len(cases) != len(CHECK):
            raise ValueError("Incomplete pair")
        controls = baseline[k]["cases"]
        if all(c["search"]["task_hold"] for c in cases) and all(
            not all(c[m]["task_hold"] for c in controls) for m in ("learned", "straight", "direct")
        ):
            gains.append(k)
        for c, old_case in zip(cases, controls, strict=True):
            if c["seed"] != old_case["seed"]:
                raise ValueError("Mismatched paired cases")
            if (
                any(old_case[m]["task_hold"] for m in ("direct", "straight", "learned"))
                and not c["search"]["task_hold"]
            ):
                losses.append([k, c["seed"]])
    people = sorted({results[k]["subject"] for k in gains})
    write(
        output / "audit.json",
        dict(
            plan=plan_hash,
            selected=selected,
            gains=gains,
            losses=losses,
            gained_people=people,
            eligible=reserved in people and len(people) >= 2 and not losses,
            scored=16,
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "roll-panel", "knee-panel", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run(**vars(args))
