"""Expand a 60 ms tracker training cache with previously unused, subject-disjoint BONES recordings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context
from pathlib import Path

import joblib
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from pm01.bones_retarget import G1_XML, load_csv
from pm01.direct_teacher_observations import root_trajectory_features
from pm01.headset_reference import OFFSETS, features, head_yaw, tracker_recording
from pm01.paths import ASSETS, CONFIG, digest, read, write


def make_rows(index_row):
    index, row = index_row
    path = bones / row["source"]
    if digest(path) != row["sha256"]:
        raise ValueError("Raw training motion hash changed: " + row["key"])
    q = load_csv(path, joints)[0]
    item = library[row["key"]]
    n = min(len(q), len(item["dof"]))
    if abs(len(q) - len(item["dof"])) > 2 or item["fps"] != 50 or n < 3:
        raise ValueError("Incompatible paired recording " + row["key"])
    xyz, rot = tracker_recording(q, model, ankles=True)
    tick = np.sort(np.random.default_rng(17311 + index).choice(n, min(96, n), replace=False))
    inputs = features(xyz, rot, OFFSETS - 6)[tick].reshape(-1, 10, 49)
    f = np.minimum(tick[:, None] + 5 * np.arange(10), len(item["dof"]) - 1)
    facing = Rotation.from_euler("z", -np.repeat(head_yaw(rot[tick, 2]), 10))
    orient = facing * Rotation.from_quat(item["root_rot"][f].reshape(-1, 4), scalar_first=True)
    root = root_trajectory_features(
        torch.from_numpy(item["root_trans_offset"][f]), torch.from_numpy(item["root_rot"][f])
    ).numpy()
    angles = item["dof"][:, order]
    vel = np.diff(angles, axis=0) * 50
    vel = np.concatenate([vel, vel[-2:-1]])
    targets = (
        np.concatenate([angles[f], vel[f], orient.as_matrix()[:, :, :2].reshape(-1, 10, 6), root], axis=2)
        .reshape(-1, 630)
        .astype("f")
    )
    if not np.isfinite(inputs).all() or not np.isfinite(targets).all():
        raise ValueError("Nonfinite sensor pose or training target")
    return inputs, targets


def prepare(a):
    global bones, model, joints, order, library
    torch.set_num_threads(1)
    bones = a.bones
    parent = read(a.pairs / "manifest.json")
    cached = read(a.cache / "complete.json")
    if (
        cached["preview"] != 3
        or digest(a.pairs / "manifest.json") != cached["pairs"]
        or digest(a.library) != parent["source_sha256"]
        or digest(a.cache / "inputs.npy") != cached["inputs"]
        or digest(a.pairs / "y.npy") != cached["labels"]
        or parent["held_hash_overlap"] != 0
    ):
        raise ValueError("Existing training source, split, or short cache does not match")
    with (CONFIG / "motions.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    banned = [r for r in rows if r["split"] != "train" and r["source"].endswith(".csv")]
    extra = read(a.reserve)["recordings"]
    held = {r["subject"] for r in banned + extra}
    hashes = {r["sha256"] for r in banned + extra}
    if held != set(parent["held_subjects"]):
        raise ValueError("Provide the same reserved people and clips as the original paired library")
    library = joblib.load(a.library, mmap_mode="r")
    eligible = {
        r["key"]: r
        for r in rows
        if r["split"] == "train"
        and r["source"].endswith(".csv")
        and r["key"] in library
        and r["sha256"] not in hashes
        and r["subject"] not in held
    }
    old = parent["keys"]
    if not set(old) <= eligible.keys() or len(old) != len(set(old)):
        raise ValueError("Source catalog overlap or duplicate training motions")
    known_hashes = {eligible[k]["sha256"] for k in old}
    unused = []
    for k, r in sorted(eligible.items()):
        if r["sha256"] not in known_hashes:
            unused.append(r)
            known_hashes.add(r["sha256"])
    if not unused:
        raise ValueError("No additional training recordings")
    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    native = read(ASSETS / "model.json")["joints_mujoco"]
    order = [native.index(n) for n in parent["order"]]
    x0 = np.load(a.cache / "inputs.npy", mmap_mode="r")
    y0 = np.load(a.pairs / "y.npy", mmap_mode="r")
    offsets = np.asarray(parent.get("clip_offsets", np.arange(len(old) + 1) * 96))
    if len(offsets) != len(old) + 1 or offsets[-1] != len(x0) or len(x0) != len(y0):
        raise ValueError("Invalid original cache row boundaries")
    for i in sorted({0, len(old) // 2, len(old) - 1}):
        control, target = make_rows((i, eligible[old[i]]))
        sl = slice(offsets[i], offsets[i + 1])
        np.testing.assert_allclose(control, x0[sl], atol=1e-5, rtol=0)
        np.testing.assert_allclose(target, y0[sl], atol=1e-5, rtol=0)
    a.output.mkdir(exist_ok=False, parents=True)
    pairs = a.output / "pairs"
    cache = a.output / "cache"
    pairs.mkdir()
    cache.mkdir()
    # The source format can have up to two fewer sensor ticks than its retargeted motion.
    # Sizes are determined from the collected batches before publishing the final arrays.
    from tempfile import TemporaryDirectory

    with (
        TemporaryDirectory(dir=a.output) as tmp,
        ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool,
    ):
        pos = list(map(int, offsets))
        for i, (x, y) in enumerate(pool.map(make_rows, enumerate(unused, start=len(old)), chunksize=4)):
            np.savez(Path(tmp) / f"{i}.npz", x=x, y=y)
            pos.append(pos[-1] + len(x))
            if (i + 1) % 250 == 0:
                print(f"{i + 1}/{len(unused)} recordings", flush=True)
        xx = np.lib.format.open_memmap(cache / "inputs.npy", mode="w+", dtype="f", shape=(pos[-1], 10, 49))
        yy = np.lib.format.open_memmap(pairs / "y.npy", mode="w+", dtype="f", shape=(pos[-1], 630))
        xx[: len(x0)] = x0
        yy[: len(y0)] = y0
        for i in range(len(unused)):
            sl = slice(pos[len(old) + i], pos[len(old) + i + 1])
            with np.load(Path(tmp) / f"{i}.npz", allow_pickle=False) as z:
                xx[sl] = z["x"]
                yy[sl] = z["y"]
        xx.flush()
        yy.flush()
    subjects = sorted(set(parent["subjects"]) | {r["subject"] for r in unused})
    write(
        pairs / "manifest.json",
        dict(
            frames=pos[-1],
            subjects=subjects,
            order=parent["order"],
            source_sha256=parent["source_sha256"],
            held_subjects=sorted(held),
            held_hash_overlap=0,
            keys=old + [r["key"] for r in unused],
            clip_offsets=pos,
            parent_manifest=cached["pairs"],
            original_clips=len(old),
            additional_clips=len(unused),
            additional_recordings={r["key"]: r["sha256"] for r in unused},
            reserve=digest(a.reserve),
        ),
    )
    write(
        cache / "complete.json",
        dict(
            inputs=digest(cache / "inputs.npy"),
            labels=digest(pairs / "y.npy"),
            pairs=digest(pairs / "manifest.json"),
            preview=3,
            frames=pos[-1],
            subjects=len(subjects),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("cache", "pairs", "reserve", "bones", "library", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Positive worker count required")
    prepare(args)
