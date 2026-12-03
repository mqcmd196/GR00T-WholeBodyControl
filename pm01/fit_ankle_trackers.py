"""Extend a trained SONIC tracker estimator with measured ankles or longer head/hand history."""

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
from pm01.headset_reference import LONG_OFFSETS, OFFSETS, ReferenceFit, features, load, tracker_recording
from pm01.paths import CONFIG, digest, read, write


def sample(job):
    index, row = job
    path = directory / row["source"]
    if digest(path) != row["sha256"]:
        raise ValueError("Wrong tracking source " + row["key"])
    q = load_csv(path, names)[0]
    xyz, rot = tracker_recording(q, model, ankles=use_ankles)
    offsets = OFFSETS if use_ankles else LONG_OFFSETS
    width = 49 if use_ankles else 31
    data = features(xyz, rot, offsets).reshape(-1, len(offsets), width)
    n = len(q)
    count = len(xs[bounds[index] : bounds[index + 1]])
    # A paired conversion may omit up to two final samples; the old head/hand inputs disambiguate.
    for end in (n, n - 1, n - 2):
        if end < count:
            continue
        t = np.sort(np.random.default_rng(17311 + index).choice(end, count, replace=False))
        result = data[t]
        if np.allclose(
            result[:, -10:, :31].reshape(-1, 310), xs[bounds[index] : bounds[index + 1]], rtol=0, atol=1e-5
        ):
            return result[:, :, 31:] if use_ankles else result[:, :-10, :]
    raise ValueError("Frame pairing failed for " + row["key"])


def fit(a):
    global directory, model, names, xs, bounds, use_ankles
    use_ankles = a.input == "ankles"
    torch.set_num_threads(a.threads)
    torch.manual_seed(1993)
    info = read(a.pairs / "manifest.json")
    n = info["frames"]
    xs = np.load(a.pairs / "x.npy", mmap_mode="r")[:n]
    y = np.load(a.pairs / "y.npy", mmap_mode="r")[:n]
    bounds = info.get("clip_offsets")
    if bounds is None:
        if n != 96 * len(info["keys"]):
            raise ValueError("Missing per-clip frame offsets")
        bounds = np.arange(len(info["keys"]) + 1) * 96
    with (CONFIG / "motions.tsv").open() as f:
        catalogue = {r["key"]: r for r in csv.DictReader(f, delimiter="\t") if r["split"] == "train"}
    directory = a.bones
    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [model.joint(i).name for i in range(1, model.njnt)]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    extra = np.empty((n, 10, 18) if use_ankles else (n, len(LONG_OFFSETS) - 10, 31), np.float32)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, data in enumerate(pool.map(sample, enumerate(catalogue[k] for k in info["keys"]), chunksize=4)):
            extra[bounds[i] : bounds[i + 1]] = data
    parent = load(a.parent)
    if use_ankles:
        raw = np.concatenate([xs.reshape(-1, 10, 31), extra], axis=2)
        sensor = torch.arange(490).reshape(10, 49)[:, :31].flatten()
    else:
        raw = np.concatenate([extra, xs.reshape(-1, 10, 31)], axis=1)
        sensor = torch.arange((len(LONG_OFFSETS) - 10) * 31, len(LONG_OFFSETS) * 31)
    x = torch.from_numpy(raw.reshape(n, -1))
    del extra
    fitted = ReferenceFit(x.shape[1])
    with torch.no_grad():
        fitted.x_mean.copy_(x.mean(0))
        fitted.x_scale.copy_(x.std(0).clamp_min(0.025))
        fitted.x_mean[sensor] = parent.x_mean
        fitted.x_scale[sensor] = parent.x_scale
        fitted.net[0].weight.zero_()
        fitted.net[0].weight[:, sensor] = parent.net[0].weight
        fitted.net[0].bias.copy_(parent.net[0].bias)
        fitted.net[1:].load_state_dict(parent.net[1:].state_dict())
        fitted.y_mean.copy_(parent.y_mean)
        fitted.y_scale.copy_(parent.y_scale)
        torch.testing.assert_close(fitted(x[:32]), parent(x[:32, sensor]), atol=3e-5, rtol=1e-4)
    optimizer = torch.optim.AdamW(fitted.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.steps, eta_min=0.00005)
    with wandb.init(
        project=a.project,
        name="PM01 head, hands and measured ankles"
        if use_ankles
        else "PM01 three trackers with two seconds of history",
        dir=str(a.output.parent),
        config=dict(training_subjects=len(info["subjects"]), frames=n, steps=a.steps, lag_ms=180, gpu_count=0),
        mode="disabled" if a.no_wandb else "online",
    ) as run:
        for iteration in range(a.steps):
            ix = torch.randint(n, (256,))
            pred = fitted(x[ix])
            err = (pred - torch.from_numpy(y[ix.numpy()])) / fitted.y_scale
            loss = torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fitted.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if iteration % 100 == 0:
                run.log(dict(update=iteration, loss=float(loss.detach())))
        temp = a.output.with_suffix(".tmp")
        torch.save(
            dict(
                format="pm01-five-point-reference-v1" if use_ankles else "pm01-long-headset-reference-v1",
                model=fitted.state_dict(),
                order=info["order"],
            ),
            temp,
        )
        temp.replace(a.output)
        write(
            a.output.with_suffix(".json"),
            dict(
                frames=n,
                pairs_sha256=digest(a.pairs / "manifest.json"),
                subjects=len(info["subjects"]),
                clips=len(info["keys"]),
                parent=digest(a.parent),
                steps=a.steps,
                weights_sha256=digest(a.output),
                wandb=run.url,
            ),
        )
        if not a.no_wandb:
            run.save(str(a.output.resolve()), base_path=str(a.output.parent.resolve()), policy="now")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pairs", "bones", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--input", choices=("ankles", "extended-headset"), default="ankles")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    fit(p.parse_args())
