"""Score the foot tracking of recorded 50 Hz teacher states against both training references."""

import argparse
import os
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
import torch

from pm01.native_action_clock import HeldActionTeacher


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "bank", "fit", "teacher", "gait", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    from pm01.evaluate import SDKWalk, build_references, settings
    from pm01.paths import SDK, digest, read, write

    torch.set_num_threads(1)
    manifest = read(args.fit / "held_references.json")
    orig = args.bank / "train.pkl"
    held_file = args.fit / "held_train.pkl"
    weights = args.teacher / "selected.npy"
    bank = read(args.bank / "bank.json")
    if (
        manifest["recipe"]["bank"] != digest(args.bank / "bank.json")
        or digest(orig) != bank["train_sha256"]
        or digest(held_file) != manifest["train_sha256"]
        or digest(weights) != manifest["recipe"]["teacher"]
    ):
        raise ValueError("Training data or teacher changed")
    original, matched = joblib.load(orig), joblib.load(held_file)
    cfg = settings()
    sdk = SDKWalk(cfg)
    teacher = HeldActionTeacher(SDK, args.gait, weights, sdk)
    nominal = sdk.kd.copy()
    params = cfg.manager_env.terminations.foot_pos_xyz.params
    if params.get("threshold_adaptive", False):
        raise ValueError("This diagnostic expects a fixed foot position threshold")
    cases = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        keys = sorted(matched)
        assert keys == sorted(manifest["accepted"])
        refs = {
            name: build_references(cfg, folder, {k: library[k] for k in keys})
            for name, library in (("original", original), ("matched", matched))
        }
        for key in keys:
            row = bank["cases"][key]
            if row["split"] != "train" or row["delay_ms"] != 0:
                raise ValueError("Expected a zero-delay training recording")
            profile = row["damping"]
            sdk.kd = nominal if profile == "nominal" else nominal.clip(*teacher.clamp)
            trace = folder / "states.npy"
            teacher.measure(
                (row["seed"], 0, profile, True, 1.3, 0.12), compensate=True, trajectory=trace
            )
            if digest(trace) != manifest["sources"][key]["pose_sha256"]:
                raise ValueError(f"Physical teacher states differ from the labels for {key}")
            poses = np.load(trace, allow_pickle=False)
            errors = {name: [] for name in refs}
            state = mujoco.MjData(sdk.m)
            for t, pose in enumerate(poses[1:]):
                state.qpos[:] = pose
                mujoco.mj_forward(sdk.m, state)
                for name in refs:
                    errors[name].append(sdk.errors(state, refs[name][key], t)["foot_pos_xyz"])
            cases[key] = {}
            for name, values in errors.items():
                above = np.flatnonzero(np.asarray(values) > params.threshold)
                cases[key][name] = dict(
                    ticks=len(values),
                    passed=len(above) == 0,
                    max_foot_error_m=float(max(values)),
                    first_exceeded_s=(int(above[0]) + 1) / 50 if len(above) else None,
                )
    write(
        args.out,
        dict(
            split="train",
            teacher=digest(weights),
            foot_position_threshold_m=params.threshold,
            passed={name: sum(r[name]["passed"] for r in cases.values()) for name in refs},
            cases=cases,
        ),
    )


if __name__ == "__main__":
    main()
