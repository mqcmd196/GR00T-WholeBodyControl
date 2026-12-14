"""Isolate the SDK integration interval and measure actual torque clipping on captured floor commands."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from pm01.evaluate import settings
from pm01.floor_drive_replay import compare_states
from pm01.floor_stand_handoff import StandingProbe
from pm01.paths import digest, read, write


def replay(trace, output):
    if output.exists():
        raise FileExistsError(output)
    recorded = read(trace)
    sdk = StandingProbe(settings())
    if recorded["joint_names"] != list(sdk.names) or recorded["sdk_dt"] != sdk.m.opt.timestep:
        raise ValueError("SDK model or command joint order differs from the original replay")
    kp, kd = np.asarray(recorded["kp"]), np.asarray(recorded["kd"])
    lo, hi = sdk.m.actuator_ctrlrange[sdk.act].T
    np.testing.assert_array_equal(hi, recorded["torque_limit"])
    result = []
    for case in recorded["cases"]:
        ref = case["states"]
        comparisons = {}
        for dt in (0.002, 0.005):
            sdk.m.opt.timestep = dt
            data = mujoco.MjData(sdk.m)
            data.qpos[:3] = ref[0]["root"]
            data.qpos[3:7] = ref[0]["quat"]
            data.qpos[sdk.q] = ref[0]["joint"]
            mujoco.mj_forward(sdk.m, data)
            fields = {k: [] for k in ("root", "quat", "joint", "landmarks")}

            def sample():
                for key, values in (
                    ("root", data.xpos[sdk.base]),
                    ("quat", data.xquat[sdk.base]),
                    ("joint", data.qpos[sdk.q]),
                    ("landmarks", data.xpos[sdk.ee]),
                ):
                    fields[key].append(values.copy())

            sample()
            saturated = np.zeros(len(lo), dtype=int)
            peak = np.zeros(len(lo))
            impulse = np.zeros(len(lo))
            for target in case["targets"]:
                for _ in range(round(recorded["dt"] / dt)):
                    demand = kp * (target - data.qpos[sdk.q]) - kd * data.qvel[sdk.dq]
                    saturated += (demand < lo) | (demand > hi)
                    peak = np.maximum(peak, abs(demand) / hi)
                    data.ctrl[sdk.act] = demand.clip(lo, hi)
                    impulse += abs(data.ctrl[sdk.act]) * dt
                    mujoco.mj_step(sdk.m, data)
                mujoco.mj_forward(sdk.m, data)
                sample()
            errors = compare_states(ref, fields)
            if dt == recorded["sdk_dt"]:
                for field, maximum in (
                    ("root_m", 1e-6),
                    ("angle_deg", 1e-4),
                    ("joint_rms_rad", 1e-5),
                    ("landmark_max_m", 1e-5),
                ):
                    if max(errors[field]) > maximum:
                        raise ValueError(f"SDK open-loop replay differs for {case['key']} in {field}")
            comparisons[f"{round(dt * 1000)}ms"] = dict(
                errors=errors,
                saturated_substeps=saturated.tolist(),
                peak_requested_fraction_of_limit=peak.tolist(),
                absolute_torque_impulse_Nms=impulse.tolist(),
                substeps=len(case["targets"]) * round(recorded["dt"] / dt),
            )
        result.append(
            dict(
                key=case["key"],
                source=case["source"],
                group=case["group"],
                delay_ms=case["delay_ms"],
                comparisons=comparisons,
            )
        )
    write(
        output,
        dict(
            trace=digest(trace),
            cases=result,
            joint_names=recorded["joint_names"],
            independent_test_used=False,
            allocated_gpu_seconds=0,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.trace, args.output)
