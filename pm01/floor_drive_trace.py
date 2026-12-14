"""Capture delayed joint targets and measured SDK motion for a paired floor-drive replay."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import EE, settings, simulate
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, remaining_reference
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance


def choose(rows, reports, rolls):
    """Use all new rolls, repeatable training successes and one failed original per support region."""
    paired = {}
    for group, report in reports.items():
        for case in report["cases"]:
            k, ms = case["clip"], case["delay_ms"]
            if k not in rows or case["damping"] != "sdk" or case["seed"] != 0 or ms not in (0, 40):
                continue
            if case["controller"] != "teacher" or case["start_frame"] != 0 or case["switch_tick"] is not None:
                raise ValueError("Unexpected training control condition")
            if ms in paired.setdefault(k, {}):
                raise ValueError("Duplicate condition")
            paired[k][ms] = case
    if not rolls <= paired.keys() or any(set(pair) != {0, 40} for pair in paired.values()):
        raise ValueError("Missing matched training delays")
    groups = {k: "roll" for k in sorted(rolls)}
    used = {rows[k]["source"] for k in groups}
    for k, cs in sorted(paired.items()):
        src = rows[k]["source"]
        if src not in used and all(c["strict_hold"] and loaded_regions(c) for c in cs.values()):
            groups[k] = "successful_floor"
            used.add(src)
    seen = set()
    for k, cs in sorted(paired.items()):
        src, region = rows[k]["source"], rows[k]["target_support"]
        if (
            src not in used
            and region not in seen
            and all(not c["source_recovered"] and loaded_regions(c) for c in cs.values())
        ):
            groups[k] = "failed_floor"
            used.add(src)
            seen.add(region)
    if {"roll", "successful_floor", "failed_floor"} != set(groups.values()):
        raise ValueError("Missing successful or failed floor comparators")
    return paired, groups


@torch.inference_mode()
def capture(work, original_panel, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    ck = work / "teacher/last.pt"
    audit = read(work / "audit.json")
    if not audit["gpu_released"] or digest(ck) != audit["last"]:
        raise ValueError("Expected a terminal teacher checkpoint")
    rows = {r["key"]: r for r in read(work / "lying-training-panel.json")["motions"]}
    if any(r["split"] != "train" for r in rows.values()):
        raise ValueError("Training references only")
    reports = {}
    for group, panel in (
        ("training", original_panel),
        ("exercises", work / "exercise-panel.json"),
        ("rolls", work / "roll-panel.json"),
    ):
        path = work / f"sdk/{group}-2400.json"
        r = read(path)
        if (
            r["teacher"] != audit["last"]
            or r["plan"] != digest(panel)
            or r["split"] != "train"
            or digest(path) != audit["milestones"]["2400"][group]["sha256"]
        ):
            raise ValueError("SDK baseline and frozen panels disagree")
        for item in read(panel)["motions"]:
            if item["key"] in rows and item["sha256"] != rows[item["key"]]["sha256"]:
                raise ValueError("Training window mismatch")
        reports[group] = r
    rolls = {r["key"] for r in read(work / "roll-panel.json")["motions"]}
    pairs, groups = choose(rows, reports, rolls)
    cfg = settings()
    sdk = StandingProbe(cfg)
    sdk.seed = 0
    limits = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*limits.joint_override_converter_param.damping_clamp)
    actor = load_actor(ck, student=False)
    refs = load_floor_references(cfg, [rows[k] for k in groups])
    cases = []

    def state(data):
        return dict(
            root=data.xpos[sdk.base].tolist(),
            quat=data.xquat[sdk.base].tolist(),
            joint=data.qpos[sdk.q].tolist(),
            velocity=data.qvel[sdk.dq].tolist(),
            landmarks=data.xpos[sdk.ee].tolist(),
        )

    for key, group in groups.items():
        src = remaining_reference(refs[key], 0)
        ref = final_pose_hold(src)
        for ms, baseline in sorted(pairs[key].items()):
            states, targets = [], []

            def record(robot, data, action, fifo):
                if not states:
                    if np.any(data.qvel):
                        raise ValueError("Expected a stationary floor start")
                    states.append(state(data))
                targets.append((fifo[0] if fifo else robot.offset + robot.scale * action).tolist())
                advance(robot, data, action, fifo)
                states.append(state(data))

            result = simulate(
                sdk,
                cfg,
                StandHandoff(actor, None, len(src["future"])),
                ref,
                ms // 20,
                steps=10,
                advance_step=record,
                observe_after_failure=True,
            )
            failure = baseline["first_failure"] if baseline["survival_s"] <= 0.2 else None
            if result["first_failure"] != failure or len(states) != 11:
                raise ValueError(f"Original first failure differs for {key}/{ms}")
            cases.append(
                dict(
                    key=key,
                    group=group,
                    source=rows[key]["source"],
                    subject=rows[key]["subject"],
                    delay_ms=ms,
                    states=states,
                    targets=targets,
                    sdk_first_failure=failure,
                    original_hold=baseline["strict_hold"],
                )
            )
    write(
        output,
        dict(
            cases=cases,
            joint_names=list(sdk.names),
            landmarks=EE,
            base="LINK_BASE",
            dt=0.02,
            sdk_dt=sdk.m.opt.timestep,
            kp=sdk.kp.tolist(),
            kd=sdk.kd.tolist(),
            passive=sdk.m.dof_damping[sdk.dq].tolist(),
            armature=sdk.m.dof_armature[sdk.dq].tolist(),
            torque_limit=sdk.m.actuator_ctrlrange[sdk.act, 1].tolist(),
            checkpoint=digest(ck),
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "original_panel", "output"):
        p.add_argument("--" + name.replace("_", "-"), dest=name, required=True, type=Path)
    capture(**vars(p.parse_args()))
