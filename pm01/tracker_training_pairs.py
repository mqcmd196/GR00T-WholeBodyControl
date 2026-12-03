"""Prepare paired three-tracker observations and PM01 training targets, including foot support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from pm01.bones_retarget import G1_XML, load_csv
from pm01.direct_teacher_observations import root_trajectory_features
from pm01.evaluate import SDKWalk, settings
from pm01.headset_reference import features, head_yaw, tracker_recording
from pm01.paths import ASSETS, CONFIG, digest, read, write


def foot_targets(sdk, item, order, times):
    """Measure sole clearance, ankle velocity and translational joint Jacobians on the reference."""
    d = mujoco.MjData(sdk.m)
    ids = [sdk.m.body("LINK_FOOT_" + side).id for side in ("L", "R")]
    feet = [np.flatnonzero((sdk.m.geom_bodyid == b) & (sdk.m.geom_contype != 0)) for b in ids]
    floor = sdk.m.geom("floor").id
    cache = {}
    for t in np.unique(np.r_[times, np.maximum(times - 1, 0), np.minimum(times + 1, len(item["dof"]) - 1)]):
        d.qpos[:3] = item["root_trans_offset"][t]
        d.qpos[3:7] = item["root_rot"][t]
        d.qpos[sdk.q] = item["dof"][t, order]
        mujoco.mj_kinematics(sdk.m, d)
        mujoco.mj_comPos(sdk.m, d)
        height = [min(mujoco.mj_geomDistance(sdk.m, d, floor, int(g), 1.0, None) for g in gs) for gs in feet]
        jac = np.zeros((2, 3, sdk.m.nv))
        for i, body in enumerate(ids):
            mujoco.mj_jacBody(sdk.m, d, jac[i], None, body)
        cache[t] = d.xpos[ids].copy(), height, jac[:, :, sdk.dq].copy()
    contact, jac = [], []
    for t in times:
        lo, hi = max(0, t - 1), min(len(item["dof"]) - 1, t + 1)
        speed = np.linalg.norm(cache[hi][0] - cache[lo][0], axis=-1) * 50 / max(1, hi - lo)
        contact.append((np.asarray(cache[t][1]) < 0.04) & (speed < 0.45))
        jac.append(cache[t][2])
    return np.asarray(contact, dtype=bool), np.asarray(jac, dtype=np.float32)


def worker(job):
    number, row = job
    csv_path = bones / row["source"]
    if digest(csv_path) != row["sha256"]:
        raise ValueError(f"Source hash mismatch for {row['key']}")
    q, _ = load_csv(csv_path, source_names)
    item = library[row["key"]]
    n = min(len(q), len(item["dof"]))
    if abs(len(q) - len(item["dof"])) > 2 or item["fps"] != 50:
        raise ValueError(f"Unpaired training clip {row['key']}")
    rng = np.random.default_rng(17311 + number)
    t = np.sort(rng.choice(n, min(96, n), replace=False))
    f = np.minimum(t[:, None] + 5 * np.arange(10), len(item["dof"]) - 1)
    xyz, rot = tracker_recording(q, source)
    orient = Rotation.from_euler("z", -np.repeat(head_yaw(rot[t, 2]), 10))
    orient = orient * Rotation.from_quat(item["root_rot"][f].reshape(-1, 4), scalar_first=True)
    root = root_trajectory_features(
        torch.from_numpy(item["root_trans_offset"][f]), torch.from_numpy(item["root_rot"][f])
    ).numpy()
    angles = item["dof"][:, order]
    dq = np.diff(angles, axis=0) * 50
    dq = np.concatenate([dq, dq[-2:-1]])
    targets = np.concatenate([angles[f], dq[f], orient.as_matrix()[:, :, :2].reshape(-1, 10, 6), root], axis=2)
    contact, jac = foot_targets(sdk, item, order, t)
    return features(xyz, rot)[t], targets.reshape(-1, 630).astype("f"), contact, jac


def main(a):
    global library, bones, source, sdk, order, source_names
    if a.clips < 1 or a.workers < 1 or (a.output / "manifest.json").exists():
        raise ValueError("Use positive clip/worker counts and a fresh paired output directory")
    torch.set_num_threads(1)
    with (CONFIG / "motions.tsv").open() as f:
        catalog = list(csv.DictReader(f, delimiter="\t"))
    banned = [r for r in catalog if r["split"] != "train" and r["source"].endswith(".csv")]
    if a.reserve:
        banned.extend(read(a.reserve)["recordings"])
    subjects = {r["subject"] for r in banned}
    hashes = {r["sha256"] for r in banned}
    library = joblib.load(a.library, mmap_mode="r")
    rows = [
        r
        for r in catalog
        if r["split"] == "train"
        and r["key"] in library
        and r["source"].endswith(".csv")
        and r["subject"] not in subjects
        and r["sha256"] not in hashes
    ]
    rows = [rows[i] for i in np.random.default_rng(178).permutation(len(rows))[: a.clips]]
    if not rows:
        raise ValueError("No eligible disjoint training clips")
    sdk = SDKWalk(settings())
    native_order = read(ASSETS / "model.json")["joints_mujoco"]
    order = [native_order.index(n) for n in sdk.names]
    bones = a.bones
    source = mujoco.MjModel.from_xml_path(str(G1_XML))
    source_names = [source.joint(i).name for i in range(1, source.njnt)]
    a.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output) as td:
        temp = Path(td)
        arrays = [
            np.lib.format.open_memmap(
                temp / (key + ".npy"), dtype=dtype, mode="w+", shape=(len(rows) * 96, *shape)
            )
            for key, dtype, shape in [
                ("x", "f4", (310,)),
                ("y", "f4", (630,)),
                ("support", "?", (2,)),
                ("jacobian", "f4", (2, 3, 24)),
            ]
        ]
        frames = 0
        offsets = [0]
        with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for i, batch in enumerate(pool.map(worker, enumerate(rows), chunksize=4)):
                count = len(batch[0])
                for dest, value in zip(arrays, batch, strict=True):
                    dest[frames : frames + count] = value
                frames += count
                offsets.append(frames)
                if (i + 1) % 250 == 0:
                    print(f"{i + 1}/{len(rows)} clips; {frames} frames", flush=True)
        for dst in arrays:
            dst.flush()
        for path in temp.glob("*.npy"):
            path.replace(a.output / path.name)
    write(
        a.output / "manifest.json",
        dict(
            frames=frames,
            clip_offsets=offsets,
            keys=[r["key"] for r in rows],
            subjects=sorted({r["subject"] for r in rows}),
            order=list(sdk.names),
            source_sha256=digest(a.library),
            held_subjects=sorted(subjects),
            held_hash_overlap=0,
            support_counts=np.bincount(
                arrays[2][:frames, 0].astype(int) + 2 * arrays[2][:frames, 1], minlength=4
            ).tolist(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("library", "bones", "output", "reserve"):
        p.add_argument("--" + n, type=Path, required=n != "reserve")
    p.add_argument("--clips", type=int, default=3600)
    p.add_argument("--workers", type=int, default=3)
    main(p.parse_args())
