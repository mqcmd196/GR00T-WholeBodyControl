"""Fit a bounded first-second joint correction on individual floor training recordings in SDK SIM."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

JOINTS = [
    f"{joint}_{side}"
    for joint in ("HIP_PITCH", "HIP_ROLL", "KNEE_PITCH", "SHOULDER_PITCH", "SHOULDER_ROLL", "ELBOW_PITCH")
    for side in ("L", "R")
]
KNOTS = (0, 10, 30, 50)
BOUND_RAD = 0.24
FIT = [(0, "sdk", 0), (0, "sdk", 20)]
CHECK = [(seed, drive, ms) for seed in (957031, 957032) for drive in ("sdk", "nominal") for ms in (0, 20, 40)]


class PrefixTeacher(StandHandoff):
    def __init__(self, teacher, boundary, actions, stand=None, *, switch_after_prefix=False):
        super().__init__(teacher, stand, boundary)
        self.actions = actions
        self.switch_after_prefix = switch_after_prefix

    def at(self, obs, ref, t, data, sdk):
        if self.switch_after_prefix and t == len(self.actions) and t < self.end:
            self.switch_tick = t
        action = super().at(obs, ref, t, data, sdk)
        if t < min(len(self.actions), self.end):
            action = action + self.actions[t]
        return action


def prefix_actions(sdk, offsets):
    """Interpolate radians in named joints, then convert to the actor's action units."""
    if offsets.shape != (2, len(JOINTS)) or not np.isfinite(offsets).all() or np.abs(offsets).max() > BOUND_RAD:
        raise ValueError("Expected two finite bounded offsets for each joint")
    names = [n.split("_", 1)[1] for n in sdk.names]
    actions = np.zeros((KNOTS[-1], len(names)), dtype=np.float32)
    for j, name in enumerate(JOINTS):
        col = names.index(name)
        actions[:, col] = np.interp(np.arange(len(actions)), KNOTS, [0, *offsets[:, j], 0]) / sdk.scale[col]
    return torch.from_numpy(actions)


def score(cases, offsets):
    return (
        sum(c["strict_hold"] for c in cases),
        sum(c["source_recovered"] for c in cases),
        min(c["survival_s"] for c in cases),
        sum(c["survival_s"] for c in cases),
        -np.linalg.norm(offsets),
    )


@torch.inference_mode()
def run(plan, policy, output):
    rows = read(plan)["motions"]
    if not rows or any(r["split"] != "train" or r["family"] != "floor" for r in rows):
        raise ValueError("Use only floor training recordings")
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected unique recording keys")
    torch.set_num_threads(1)
    cfg = settings()
    refs = load_floor_references(cfg, rows)
    sdk = StandingProbe(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    drives = {"sdk": nominal.clip(*clamp), "nominal": nominal}
    teacher = load_actor(policy, student=False)
    outputs = {}
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        plan=digest(plan),
        teacher=digest(policy),
        frames=KNOTS,
        joints=JOINTS,
        bound_rad=BOUND_RAD,
        fit=FIT,
        check=CHECK,
        generations=3,
        samples_per_generation=12,
        rng=496128,
        criterion=(
            "Require net gains in strict holds on two clips, with gains at both new seeds "
            "and at least two delays on each clip."
        ),
        actor_type="direct-reference teacher",
    )
    write(output / "protocol.json", protocol)
    for row in sorted(rows, key=lambda r: r["key"]):
        original = refs[row["key"]]
        ref = final_pose_hold(original)
        boundary = len(original["future"])

        def replay(offsets, conditions):
            actions = prefix_actions(sdk, offsets)
            cases = []
            for seed, drive, ms in conditions:
                sdk.seed = seed
                sdk.kd = drives[drive]
                controller = PrefixTeacher(teacher, boundary, actions)
                measured = measure_hold(sdk, cfg, controller, ref, ms)
                cases.append(dict(seed=seed, damping=drive, delay_ms=ms, **measured))
            return cases

        zero = np.zeros((2, len(JOINTS)))
        initial = replay(zero, FIT)
        best, fitted = zero, initial
        history = []
        rng = np.random.default_rng(protocol["rng"])
        center = zero
        for sigma in (0.13, 0.09, 0.06):
            candidates = [(score(fitted, best), best, fitted)]
            for noise in rng.normal(size=(protocol["samples_per_generation"], *zero.shape)):
                offsets = np.clip(center + sigma * noise, -BOUND_RAD, BOUND_RAD)
                cases = replay(offsets, FIT)
                candidates.append((score(cases, offsets), offsets, cases))
            candidates.sort(key=lambda entry: entry[0], reverse=True)
            _, best, fitted = candidates[0]
            center = np.mean([entry[1] for entry in candidates[:3]], axis=0)
            history.append(dict(offsets_rad=best.tolist(), fit_score=list(score(fitted, best))))
        paired = []
        for parent, candidate in zip(replay(zero, CHECK), replay(best, CHECK), strict=True):
            paired.append(dict(parent=parent, candidate=candidate))
        gains = [
            p["candidate"] for p in paired if p["candidate"]["strict_hold"] and not p["parent"]["strict_hold"]
        ]
        lost = sum(p["parent"]["strict_hold"] and not p["candidate"]["strict_hold"] for p in paired)
        passed = (
            len({c["seed"] for c in gains}) == 2 and len({c["delay_ms"] for c in gains}) >= 2 and len(gains) > lost
        )
        outputs[row["key"]] = dict(
            baseline_fit=initial,
            selected_fit=fitted,
            history=history,
            offsets_rad=best.tolist(),
            paired=paired,
            gained=len(gains),
            lost=lost,
            qualifies=passed,
        )
        write(output / "clips.json", outputs)
    write(
        output / "complete.json",
        dict(clips=len(outputs), qualifies=sum(v["qualifies"] for v in outputs.values()) >= 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "policy", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.policy, args.output)
