"""Replay floor teachers and hand over once the upper body unloads in SDK simulation."""

import argparse
from collections import Counter, deque
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings
from pm01.floor_approach_command import loaded_hold
from pm01.floor_contact_state import region
from pm01.floor_physical_references import REPLAY_SEEDS
from pm01.floor_pose_transfer import DELAYS, PoseProbe
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_references import contact_group
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class LoadRelease:
    def __init__(self):
        self.loaded = False
        self.unloaded_ticks = 0
        self.release_tick = None

    def update(self, tick, peak_upper_fraction, leg_contact):
        if peak_upper_fraction >= 0.1:
            self.loaded = True
            self.unloaded_ticks = 0
        elif self.loaded:
            self.unloaded_ticks += 1
        if self.release_tick is None and self.unloaded_ticks >= 5 and leg_contact:
            self.release_tick = tick


class LoadHandoff(StandHandoff):
    def __init__(self, parent, adapted, boundary, mode):
        super().__init__(parent, None, boundary)
        self.parent, self.adapted, self.mode = parent, adapted, mode
        self.contact = LoadRelease()
        self.last_interval = deque(maxlen=16)
        self.parent_ticks = 0
        self.adapted_ticks = 0

    def at(self, obs, ref, t, data, sdk):
        upper = Counter()
        for b, force in sdk.nonfoot_load(data).items():
            group = contact_group(sdk.m.body(b).name)
            if group:
                upper[group] += force / sdk.weight_n
        support = sorted(sdk.m.body(b).name for b in sdk.floor_bodies(data))
        maximum = max(upper.values(), default=0.0)
        self.contact.update(t, maximum, any(region(n) in (2, 3) for n in support))
        use_parent = self.mode == "parent" or (self.mode == "handoff" and self.contact.release_tick is not None)
        self.rise = self.parent if use_parent else self.adapted
        self.parent_ticks += int(use_parent)
        self.adapted_ticks += int(not use_parent)
        action = super().at(obs, ref, t, data, sdk)
        relative = rot(data.xquat[sdk.base]) * rot(ref["root_quat_w"][t]).inv()
        self.last_interval.append(
            dict(
                tick=t,
                pelvis_z=float(data.xpos[sdk.base, 2]),
                orientation_error_deg=float(np.degrees(relative.magnitude())),
                upper_weight_fraction=float(maximum),
                support=support,
                joint_target_rad=(sdk.offset + sdk.scale * action.flatten().numpy().clip(-20, 20)).tolist(),
            )
        )
        return action


def check_control(result, expected):
    for k in (
        "floor_start",
        "source_recovered",
        "strict_hold",
        "hold_ticks",
        "upright_feet_only_ticks",
        "survival_s",
    ):
        if result[k] != expected[k]:
            raise ValueError(f"Archived closed-loop control differs in {k}")
    a, b = result["first_failure"], expected["first_failure"]
    if (a is None) != (b is None) or (a and a["reasons"] != b["reasons"]):
        raise ValueError("Archived and current first failure differ")
    if a:
        np.testing.assert_allclose(list(a["errors"].values()), [b["errors"][k] for k in a["errors"]], atol=1e-6)
    if loaded_hold(result) != loaded_hold(expected):
        raise ValueError("Upper-body-loaded hold differs")


@torch.inference_mode()
def run(work, capture, fitted, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    source = read(capture)
    audit = read(fitted / "audit.json")
    checkpoint = work / "teacher/last.pt"
    if audit["split"] != "train" or audit["capture"] != digest(capture) or audit["source"] != digest(checkpoint):
        raise ValueError("Parent, training capture and fitted comparison must match")
    rows = {k: r for k, r in source["records"].items() if r["geometry"]["accepted"]}
    if not rows or any(r["split"] != "train" for r in rows.values()):
        raise ValueError("Only measured training references may be replayed")
    cfg = settings()
    sdk = PoseProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    refs = load_floor_references(cfg, list(rows.values()))
    parent = load_actor(checkpoint, student=False)
    candidate = load_actor(checkpoint, student=False)
    original = parent.actor_module.network[-1]
    current = candidate.actor_module.network[-1]
    records = {}
    totals = {ms: dict(parent=0, adapted=0, handoff=0) for ms in DELAYS}
    gains, losses = [], []
    for subject, fold in audit["folds"].items():
        f = fitted / f"head-{subject}.pt"
        if fold["weight_sha256"] != digest(f) or any(
            subject in (rows[k]["subject"], rows[k]["donor_subject"]) for k in fold["fit"]
        ):
            raise ValueError("Changed person-specific fit")
        delta = torch.load(f, map_location="cpu", weights_only=True)
        current.weight.copy_(original.weight + delta["weight_delta"])
        current.bias.copy_(original.bias + delta["bias_delta"])
        for k in fold["held"]:
            if k in records or subject != rows[k]["subject"]:
                raise ValueError("Duplicate or misassigned held source")
            ref = final_pose_hold(refs[k])
            prev = {
                mode: {(c["seed"], c["delay_ms"]): c for c in cases}
                for mode, cases in (("parent", rows[k]["cases"]), ("adapted", fold["cases"][k]))
            }
            scores = {}
            records[k] = {}
            for mode in ("parent", "adapted", "handoff"):
                cases = []
                for seed in REPLAY_SEEDS:
                    sdk.seed = seed
                    for ms in DELAYS:
                        controller = LoadHandoff(parent, candidate, len(refs[k]["future"]), mode)
                        c = measure_hold(sdk, cfg, controller, ref, ms)
                        if mode in prev:
                            check_control(c, prev[mode][seed, ms])
                        cases.append(
                            dict(
                                seed=seed,
                                delay_ms=ms,
                                **c,
                                release_tick=controller.contact.release_tick,
                                upper_load_seen=controller.contact.loaded,
                                parent_ticks=controller.parent_ticks,
                                adapted_ticks=controller.adapted_ticks,
                                last_commands=list(controller.last_interval) if k in audit["losses"] else [],
                            )
                        )
                        totals[ms][mode] += int(loaded_hold(c))
                records[k][mode] = cases
                scores[mode] = all(map(loaded_hold, cases))
            if scores["handoff"] and not scores["parent"]:
                gains.append(k)
            if scores["parent"] and not scores["handoff"]:
                losses.append(k)
            write(output.with_suffix(".partial.json"), dict(total_sources=len(rows), records=records))
    if set(records) != set(rows):
        raise ValueError("Missing held source")
    people = sorted({rows[k]["subject"] for k in gains})
    eligible = len(people) >= 2 and not losses and all(v["handoff"] >= v["parent"] for v in totals.values())
    write(
        output,
        dict(
            capture=digest(capture),
            fit=digest(fitted / "audit.json"),
            teacher=digest(checkpoint),
            split="train",
            records=records,
            totals=totals,
            gains=gains,
            losses=losses,
            gained_people=people,
            eligible=eligible,
            independent_test_used=False,
            gpu_seconds=0,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "capture", "fitted", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    run(**vars(p.parse_args()))
