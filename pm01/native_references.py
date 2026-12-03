"""Generate 50 Hz PM01 references from a physically verified native running teacher."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tempfile
import os

import joblib
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from pm01 import native_speed


def initialize(sdk, gait, weights):
    from pm01.multimotion_audit import MotionAudit

    global audit
    native_speed.init_worker(sdk, gait, weights)
    audit = MotionAudit()


def convert(poses, official_model, adapt, *, geometry=None):
    geometry = audit if geometry is None else geometry
    model = geometry.model
    names = [model.joint(i).name for i in range(1, model.njnt)]
    addresses = [official_model.joint(n).qposadr[0] for n in names]
    if len(set(addresses)) != 24 or sorted(addresses) != list(range(7, 31)):
        raise ValueError("Incompatible EDU joint names or positions")
    q = poses[:, addresses]
    root = poses[:, :3].copy()
    root[:, :2] -= root[0, :2]
    quat = poses[:, 3:7]
    if not np.isfinite(poses).all() or not np.allclose(np.linalg.norm(quat, axis=1), 1):
        raise ValueError("Invalid serial SDK trajectory")
    sdk_data = mujoco.MjData(official_model)
    bodies = [(i, official_model.body(model.body(i).name).id) for i in range(1, model.nbody)]
    errors = []
    for f in (0, len(q) // 2, len(q) - 1):
        sdk_data.qpos[:] = poses[f]
        geometry.data.qpos[:] = np.r_[poses[f, :7], q[f]]
        mujoco.mj_forward(official_model, sdk_data)
        mujoco.mj_forward(model, geometry.data)
        errors.extend(np.linalg.norm(geometry.data.xpos[i] - sdk_data.xpos[j]) for i, j in bodies)
    fk_error = float(max(errors))
    if fk_error > 0.001:
        raise ValueError(f"Named-body FK disagreement {fk_error:.6f} m")
    correction = dict(raw_fk_max_m=fk_error)
    if adapt:
        from pm01.bones_retarget import VertexFloorLimit

        limits = model.jnt_range[1:]
        mid = limits.mean(axis=1)[:, None]
        low, high = (mid + 0.9 * (limits - mid)).T
        bounded = q.clip(low, high)
        floor = VertexFloorLimit(model, geometry)
        lift = np.empty(len(q))
        for f in range(len(q)):
            geometry.data.qpos[:] = np.r_[root[f], quat[f], bounded[f]]
            mujoco.mj_forward(model, geometry.data)
            lift[f] = max(0.0, -floor.minimum(geometry.data))
        # Least nonnegative envelope that clears the mesh everywhere and
        # changes by at most 4 mm per 20 ms tick.
        for j in range(1, len(lift)):
            lift[j] = max(lift[j], lift[j - 1] - 0.004)
        for j in range(len(lift) - 2, -1, -1):
            lift[j] = max(lift[j], lift[j + 1] - 0.004)
        correction.update(
            max_joint_rad=float(np.abs(bounded - q).max()),
            max_lift_m=float(lift.max()),
            mean_lift_m=float(lift.mean()),
        )
        q = bounded
        root[:, 2] += lift
    pose = np.concatenate(
        (
            Rotation.from_quat(quat, scalar_first=True).as_rotvec()[:, None],
            q[:, :, None] * model.jnt_axis[1:],
        ),
        axis=1,
    )
    return dict(
        fps=50,
        root_trans_offset=root.astype("f"),
        root_rot=quat.astype("f"),
        dof=q.astype("f"),
        pose_aa=pose.astype("f"),
    ), correction


def reference(task):
    split, seed, delay, damping, adapt = task
    teacher = native_speed.teacher
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trace.npy"
        row = teacher.measure(
            (seed, delay, damping, True, 1.3, 0.12), compensate=True, trajectory=path
        )
        item, correction = convert(np.load(path, allow_pickle=False), teacher.model, adapt)
    geometry = audit.check(item)
    key = f"{split}-run-{seed}-{delay}-{damping}"
    return (
        key,
        item,
        dict(
            split=split,
            seed=seed,
            delay_ms=delay,
            damping=damping,
            native=row,
            reference_conversion=correction,
            geometry=geometry,
            qualified=bool(row["fast"] and geometry["accepted"]),
        ),
    )


def main():
    import wandb

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "sdk", "gait", "teacher", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--adapt-geometry",
        action="store_true",
        help="Project SDK joint angles into training soft limits and clear URDF foot mesh collisions",
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--train-starts", type=int, default=8)
    p.add_argument("--validation-starts", type=int, default=2)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if not (1 <= a.train_starts <= 1000 and 1 <= a.validation_starts <= 1000 and a.workers >= 1):
        p.error("Invalid number of seeds or workers")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    from pm01.paths import read, write, digest

    weights = a.teacher / "selected.npy"
    result = read(a.teacher / "complete.json")
    released = all(
        len(result[k]) == 12 and all(r["fast"] and r["completed"] for r in result[k])
        for k in ("validation", "confirmation")
    )
    if (
        not released
        or result["selected_sha256"] != digest(weights)
        or result.get("target") != "prior"
    ):
        raise ValueError("A qualified 12×45 native teacher and its measured cases are required")
    a.out.mkdir(parents=True, exist_ok=True)
    if any((a.out / f).exists() for f in ("bank.json", "train.pkl", "validation.pkl")):
        p.error("Use a fresh destination")
    tasks = [
        (split, start + i, d, profile, a.adapt_geometry)
        for split, start, n in [
            ("train", 201000, a.train_starts),
            ("validation", 211000, a.validation_starts),
        ]
        for i in range(n)
        for d in (0, 20, 40)
        for profile in ("nominal", "sdk")
    ]
    table = {}
    libraries = {"train": {}, "validation": {}}
    with (
        ProcessPoolExecutor(
            a.workers, initializer=initialize, initargs=(a.sdk, a.gait, weights)
        ) as pool,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="Native running references in PM01 geometry",
            dir=str(a.out),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):
        for key, item, row in pool.map(reference, tasks):
            table[key] = row
            if row["qualified"] or row["split"] == "validation":
                libraries[row["split"]][key] = item
            run.log(dict(processed=len(table), eligible_train=len(libraries["train"])))
        for split, lib in libraries.items():
            tmp = a.out / (split + ".pkl.tmp")
            joblib.dump(lib, tmp)
            tmp.replace(a.out / (split + ".pkl"))
        write(
            a.out / "bank.json",
            dict(
                teacher=digest(weights),
                cases=table,
                geometry_adapted=a.adapt_geometry,
                train_sha256=digest(a.out / "train.pkl"),
                validation_sha256=digest(a.out / "validation.pkl"),
                accepted_train=len(libraries["train"]),
                validation_cases=len(libraries["validation"]),
                wandb=run.url,
            ),
        )
        if not a.no_wandb:
            run.save(
                str((a.out / "bank.json").resolve()), base_path=str(a.out.resolve()), policy="now"
            )


if __name__ == "__main__":
    main()
