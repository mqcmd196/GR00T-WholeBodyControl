"""Measure floor tracking errors in the heading-independent angular motion of the pelvis."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.floor_tilt_rate import DT, LOW, MIN_RATE, PREVIEW
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class TiltProbe(StandingProbe):
    def init(self, ref):
        self.active = self.slow = self.reverse = 0
        self.projection = self.demand = self.credit = self.max_error = 0.0
        return super().init(ref)

    def errors(self, data, ref, tick):
        if tick + PREVIEW < self.boundary and ref["root_pos_w"][tick, 2] < LOW:
            desired = (self.ref_gravity[tick + PREVIEW] - self.ref_gravity[tick]) / (DT * PREVIEW)
            speed = np.linalg.norm(desired)
            if speed >= MIN_RATE:
                rotation = data.xmat[self.base].reshape(3, 3)
                gravity = -rotation[2]
                local = np.empty(6)
                mujoco.mj_objectVelocity(self.m, data, mujoco.mjtObj.mjOBJ_XBODY, self.base, local, 1)
                rate = np.cross(gravity, local[:3])
                # Independent world-frame velocity and transform into the pelvis axes.
                world = np.empty(6)
                mujoco.mj_objectVelocity(self.m, data, mujoco.mjtObj.mjOBJ_XBODY, self.base, world, 0)
                expected = rotation.T @ np.cross([0.0, 0.0, -1.0], world[:3])
                error = float(np.max(np.abs(rate - expected)))
                if not error <= 1e-5:
                    raise RuntimeError(f"SDK tilt-rate readback differs by {error}")
                self.max_error = max(self.max_error, error)
                projected = float(rate @ desired / speed)
                self.active += 1
                self.slow += int(projected < 0.5 * speed)
                self.reverse += int(projected < 0)
                self.projection += projected
                self.demand += float(speed)
                self.credit += float(max(0.0, 1.0 - np.linalg.norm(rate - desired) / speed))
        return super().errors(data, ref, tick)


@torch.inference_mode()
def measure(work, panel, output):
    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    rows = read(work / "lying-training-panel.json")["motions"]
    by_key = {r["key"]: r for r in rows}
    if len(by_key) != len(rows) or any(r["split"] != "train" for r in rows):
        raise ValueError("Expected unique training windows")
    checkpoint = work / "teacher/last.pt"
    cfg = settings()
    probe = TiltProbe(cfg)
    probe.kd = probe.kd.clip(
        *OmegaConf.load(
            SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
        ).joint_override_converter_param.damping_clamp
    )
    probe.seed = 0
    refs = load_floor_references(cfg, rows)
    actor = load_actor(checkpoint, student=False)
    cases = {}
    for group, manifest in (("training", panel), ("exercises", work / "exercise-panel.json")):
        record = read(work / f"sdk/{group}-2400.json")
        if (
            record["teacher"] != digest(checkpoint)
            or record["split"] != "train"
            or record["plan"] != digest(manifest)
        ):
            raise ValueError("Saved control differs from this teacher or training data")
        panel_rows = {r["key"]: r for r in read(manifest)["motions"] if r["split"] == "train"}
        for case in record["cases"]:
            key = case["clip"]
            if (
                key not in by_key
                or case["delay_ms"] not in (0, 40)
                or case["damping"] != "sdk"
                or case["seed"] != 0
            ):
                continue
            if (
                panel_rows[key]["sha256"] != by_key[key]["sha256"]
                or case["start_frame"] != 0
                or case["controller"] != "teacher"
            ):
                raise ValueError("Initial training condition differs")
            ref = refs[key]
            ident = f"{key}/{case['delay_ms']}"
            if ident in cases:
                raise ValueError("Duplicate SDK condition")
            probe.boundary = len(ref["future"])
            probe.ref_gravity = rot(ref["root_quat_w"]).inv().apply([0.0, 0.0, -1.0])
            result = measure_hold(
                probe, cfg, StandHandoff(actor, None, probe.boundary), final_pose_hold(ref), case["delay_ms"]
            )
            for field in ("first_failure", "survival_s", "source_recovered", "strict_hold", "hold_ticks"):
                if result[field] != case[field]:
                    raise ValueError(f"Control replay differs for {ident} in {field}")
            failure = case["first_failure"] or {}
            cases[ident] = dict(
                key=key,
                delay_ms=case["delay_ms"],
                source=by_key[key]["source"],
                subject=by_key[key]["subject"],
                orientation_failure="anchor_ori_full" in failure.get("reasons", []),
                active=probe.active,
                slow=probe.slow,
                reverse=probe.reverse,
                rate_sum=probe.projection,
                desired_sum=probe.demand,
                credit_sum=probe.credit,
                physical_readback_max=probe.max_error,
                strict_hold=case["strict_hold"],
            )
    verified_keys = {c["key"] for c in cases.values()}
    if not cases or len(cases) != 2 * len(verified_keys):
        raise ValueError("Incomplete paired training control trials")
    write(
        output,
        dict(
            split="train",
            teacher=digest(checkpoint),
            panel=digest(work / "lying-training-panel.json"),
            cases=cases,
            unmeasured=sorted(by_key.keys() - verified_keys),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "panel", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    measure(**vars(p.parse_args()))
