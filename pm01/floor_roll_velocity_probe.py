"""Replay training rolls from rest and with the incoming velocities of the same reference."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings
from pm01.floor_stand_handoff import (
    StandHandoff,
    StandingProbe,
    final_pose_hold,
    measure_hold,
    remaining_reference,
)
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class MovingFloorStart(StandingProbe):
    def init(self, ref):
        data = super().init(ref)
        data.qvel[:3] = ref["body_lin_vel_w"][0, 0]
        data.qvel[3:6] = rot(data.qpos[3:7]).inv().apply(ref["body_ang_vel_w"][0, 0])
        data.qvel[self.dq] = ref["dof_vel"][0]
        mujoco.mj_forward(self.m, data)
        self.early = [self.floor_bodies(data)]
        self.early_loads = [self.nonfoot_load(data)]
        return data


@torch.inference_mode()
def measure(panel, stationary, teacher, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    rows = read(panel)["motions"]
    record = read(stationary)
    if (
        not rows
        or any(r["split"] != "train" for r in rows)
        or record["split"] != "train"
        or record["teacher"] != digest(teacher)
        or record["plan"] != digest(panel)
        or record["start_frames"] != [0]
        or record["hold_ticks"] != 100
    ):
        raise ValueError("Expected matched training rolls and completed stationary teacher probes")
    cfg = settings()
    refs = load_floor_references(cfg, rows)
    probes = {"rest": StandingProbe(cfg), "reference_velocity": MovingFloorStart(cfg)}
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    for sdk in probes.values():
        sdk.seed = 0
        sdk.kd = sdk.kd.clip(*clamp)
    actor = load_actor(teacher, student=False)
    result = []
    expected = {(r["key"], ms) for r in rows for ms in (0, 40)}
    if len(expected) != 2 * len(rows):
        raise ValueError("Repeated training window")
    for case in record["cases"]:
        if (
            case["controller"] != "teacher"
            or case["seed"] != 0
            or case["damping"] != "sdk"
            or case["delay_ms"] not in (0, 40)
        ):
            continue
        key, ms = case["clip"], case["delay_ms"]
        if (key, ms) not in expected or case["start_frame"] or case["switch_tick"] is not None:
            raise ValueError("Unexpected stationary condition")
        expected.remove((key, ms))
        ref = remaining_reference(refs[key], 0)
        full = final_pose_hold(ref)
        scores = {}
        for mode, sdk in probes.items():
            handoff = StandHandoff(actor, None, len(ref["future"]))
            r = measure_hold(sdk, cfg, handoff, full, ms)
            scores[mode] = {
                k: r[k] for k in ("strict_hold", "source_recovered", "survival_s", "first_failure")
            }
            if mode == "rest" and any(r[k] != case[k] for k in scores[mode]):
                raise ValueError(f"Stationary SDK replay differs for {key} at {ms} ms")
        result.append(
            dict(
                clip=key,
                delay_ms=ms,
                reference_base_speed_m_s=float(np.linalg.norm(ref["body_lin_vel_w"][0, 0])),
                reference_base_spin_rad_s=float(np.linalg.norm(ref["body_ang_vel_w"][0, 0])),
                **scores,
            )
        )
    if expected:
        raise ValueError("Missing original SDK conditions")
    write(
        output,
        dict(
            cases=result,
            panel=digest(panel),
            teacher=digest(teacher),
            baseline=digest(stationary),
            independent_test_used=False,
            allocated_gpu_seconds=0,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "stationary", "teacher", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    measure(**vars(p.parse_args()))
