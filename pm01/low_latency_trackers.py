"""Fit a short-lookahead five-point estimator with intermittent ankle observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
import torch
import wandb

from pm01.bones_retarget import G1_XML, load_csv
from pm01.headset_reference import OFFSETS, load, tracker_measurements, tracker_recording
from pm01.paths import CONFIG, digest, read, write


def training_inputs(index_key):
    i, key = index_key
    row = catalog[key]
    path = bones / row["source"]
    if digest(path) != row["sha256"]:
        raise ValueError("Changed training recording " + key)
    q, _ = load_csv(path, joint_names)
    xyz, quat = tracker_recording(q, skeleton, ankles=True)
    frame, _ = tracker_measurements(xyz, quat)
    count = bounds[i + 1] - bounds[i]
    for n in (len(q), len(q) - 1, len(q) - 2):
        if n < count:
            continue
        t = np.sort(np.random.default_rng(17311 + i).choice(n, count, replace=False))
        ids = np.clip(t[:, None] + OFFSETS, 0, len(q) - 1)
        if np.allclose(frame[ids, :31].reshape(count, -1), original[bounds[i] : bounds[i + 1]], rtol=0, atol=1e-5):
            return frame[np.clip(t[:, None] + offsets, 0, len(q) - 1)]
    raise ValueError("Frame pairing failed for " + key)


def prepare(a):
    global skeleton, joint_names, catalog, bones, bounds, offsets, original
    source = read(a.pairs / "manifest.json")
    n = source["frames"]
    bounds = np.array(source.get("clip_offsets", np.arange(len(source["keys"]) + 1) * 96))
    if bounds[-1] != n or not (0 <= a.preview <= 9):
        raise ValueError("Invalid pair count or preview")
    bones = a.bones
    offsets = OFFSETS - (9 - a.preview)
    with (CONFIG / "motions.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    catalog = {r["key"]: r for r in rows if r["split"] == "train"}
    forbidden = {r["subject"] for r in rows if r["split"] != "train" and r["source"].endswith(".csv")}
    if forbidden & set(source["subjects"]):
        raise ValueError("Person overlap between training and evaluation")
    a.cache.mkdir(parents=True, exist_ok=True)
    if (a.cache / "complete.json").exists():
        raise ValueError("Feature cache already complete")
    skeleton = mujoco.MjModel.from_xml_path(str(G1_XML))
    joint_names = [skeleton.joint(i).name for i in range(1, skeleton.njnt)]
    original = np.load(a.pairs / "x.npy", mmap_mode="r")
    dest = a.cache / "inputs.npy"
    temp = a.cache / "inputs.partial.npy"
    buf = np.lib.format.open_memmap(temp, mode="w+", dtype="f", shape=(n, 10, 49))
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, part in enumerate(pool.map(training_inputs, enumerate(source["keys"]), chunksize=6)):
            buf[bounds[i] : bounds[i + 1]] = part
    buf.flush()
    del buf
    temp.replace(dest)
    write(
        a.cache / "complete.json",
        dict(
            inputs=digest(dest),
            pairs=digest(a.pairs / "manifest.json"),
            labels=digest(a.pairs / "y.npy"),
            preview=a.preview,
            frames=int(n),
            subjects=len(source["subjects"]),
        ),
    )


def fit(a):
    meta = read(a.cache / "complete.json")
    if (
        digest(a.cache / "inputs.npy") != meta["inputs"]
        or digest(a.pairs / "y.npy") != meta["labels"]
        or digest(a.pairs / "manifest.json") != meta["pairs"]
    ):
        raise ValueError("Training inputs changed")
    torch.manual_seed(19813)
    torch.set_num_threads(2)
    device = torch.device(a.device)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("This fit uses one allocated GPU")
    x = torch.tensor(np.load(a.cache / "inputs.npy", mmap_mode="r"), device=device)
    y = torch.tensor(np.load(a.pairs / "y.npy", mmap_mode="r")[: len(x)], device=device)
    estimator = load(a.parent).to(device)
    teacher_targets = None
    if not estimator.ankles:
        if estimator.net[0].in_features != 310:
            raise ValueError("Expected a standard head-and-hands parent")
        x = x[:, :, :31]
        teacher_x = torch.tensor(np.load(a.pairs / "x.npy", mmap_mode="r")[: len(x)], device=device)
        with torch.no_grad():
            teacher_targets = torch.cat([estimator(batch) for batch in teacher_x.split(1024)])
        del teacher_x
    optim = torch.optim.AdamW(estimator.parameters(), lr=a.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, a.steps, eta_min=a.lr * 0.1)
    fields = [[31, 32, 33, *range(37, 43)], [34, 35, 36, *range(43, 49)]]
    if not estimator.ankles:
        fields = []
    a.output.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group="pm01-responsive-sim",
        name="PM01 short preview with " + ("ankles" if estimator.ankles else "head and hands"),
        dir=str(a.output),
        config=dict(
            **meta,
            steps=a.steps,
            drop_fraction=a.dropout if estimator.ankles else 0,
            long_teacher_weight=0.5 if teacher_targets is not None else 0,
            lr=a.lr,
            parent=digest(a.parent),
            gpu_count=int(device.type == "cuda"),
        ),
    ) as wb:
        for step in range(1, a.steps + 1):
            ix = torch.randint(len(x), (512,), device=device)
            z = x[ix]
            for columns in fields:
                # Each sensor can disappear over a contiguous piece of the ten-sample observation.
                drop = torch.rand((len(ix), 1), device=device) < a.dropout
                start = torch.randint(-9, 10, (len(ix), 1), device=device)
                length = torch.randint(2, 21, (len(ix), 1), device=device)
                times = torch.arange(10, device=device)
                mask = drop & (times >= start) & (times < start + length)
                z[:, :, columns] = z[:, :, columns].masked_fill(mask[:, :, None], 0)
            prediction = estimator(z.flatten(1))
            err = (prediction - y[ix]) / estimator.y_scale
            loss = torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err))
            if teacher_targets is not None:
                residual = (prediction - teacher_targets[ix]) / estimator.y_scale
                loss += 0.5 * torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual))
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(estimator.parameters(), 1, error_if_nonfinite=True)
            optim.step()
            schedule.step()
            if step % 100 == 0:
                wb.log({"update": step, "train_loss": loss.item()})
            if step in (a.steps // 2, a.steps):
                target = a.output / f"step-{step}.pt"
                tmp = target.with_suffix(".tmp")
                torch.save(
                    dict(
                        format="pm01-five-point-short-preview-v1"
                        if estimator.ankles
                        else "pm01-three-point-short-preview-v1",
                        preview=int(meta["preview"]),
                        model=estimator.state_dict(),
                        order=read(a.pairs / "manifest.json")["order"],
                    ),
                    tmp,
                )
                tmp.replace(target)
                wb.save(str(target), base_path=str(a.output), policy="now")
        write(a.output / "complete.json", dict(**meta, steps=a.steps, wandb=wb.url, weights=digest(target)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="stage", required=True)
    prep = cmd.add_parser("prepare")
    train = cmd.add_parser("fit")
    for sub in (prep, train):
        sub.add_argument("--pairs", type=Path, required=True)
        sub.add_argument("--cache", type=Path, required=True)
    prep.add_argument("--bones", type=Path, required=True)
    prep.add_argument("--preview", type=int, default=3)
    prep.add_argument("--workers", type=int, default=3)
    train.add_argument("--parent", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), required=True)
    train.add_argument("--dropout", type=float, default=0.22)
    train.add_argument("--lr", type=float, default=0.00025)
    train.add_argument("--steps", type=int, default=8000)
    args = p.parse_args()
    (prepare if args.stage == "prepare" else fit)(args)
