"""Tune ankle completion with paired, fully tracked SONIC predictions during training."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pm01.headset_reference import ReferenceFit, load
from pm01.paths import CONFIG, digest, read, write


def train(a):
    import wandb

    torch.set_num_threads(2)
    torch.manual_seed(1370964)
    receipt = read(a.fit / "fit.json")
    weights = a.fit / "tracker.pt"
    data_path = a.cache / "inputs.npy"
    if (
        digest(weights) != receipt["checkpoint_sha256"]
        or digest(data_path) != receipt["inputs"]
        or digest(a.pairs / "manifest.json") != receipt["pairs"]
    ):
        raise ValueError("Expected the original ankle fit and its paired recording cache")
    model = load(weights).requires_grad_(False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if state["format"] != "pm01-inferred-ankles-v1":
        raise ValueError("Expected a fitted ankle completion model")
    model.weights.requires_grad_(True)
    model.bias.requires_grad_(True)
    teacher = model.parent
    normalizers = [layer.y_scale for layer in teacher.modules() if isinstance(layer, ReferenceFit)]
    if len(normalizers) != 1:
        raise ValueError("Expected one reference estimator with a trained output scale")
    scale = normalizers[0].clamp_min(0.01)
    sources = read(a.pairs / "manifest.json")
    with (CONFIG / "motions.tsv").open() as f:
        catalog = {r["key"]: r["subject"] for r in csv.DictReader(f, delimiter="\t") if r["split"] == "train"}
    subjects = set(receipt["training_people"])
    if (
        subjects & (set(receipt["calibration_people"]) | set(sources["held_subjects"]))
        or sources["held_hash_overlap"]
    ):
        raise ValueError("Person or recording overlap in the training split")
    bounds = np.asarray(sources.get("clip_offsets", np.arange(len(sources["keys"]) + 1) * 96))
    data = np.load(data_path, mmap_mode="r", allow_pickle=False)
    if bounds[0] != 0 or bounds[-1] != len(data):
        raise ValueError("Wrong training recording boundaries")
    ids = np.flatnonzero(np.repeat([catalog[k] in subjects for k in sources["keys"]], np.diff(bounds)))
    rng = np.random.default_rng(1370964)
    optim = torch.optim.Adam([model.weights, model.bias], lr=0.0002)
    a.output.mkdir(parents=True, exist_ok=False)
    actual_missing = 0
    with wandb.init(
        project=a.project,
        group="pm01-command-recovery",
        name="Paired ankle loss and reconnection",
        dir=str(a.output),
        mode="disabled" if a.no_wandb else "online",
    ) as run:
        for step in range(1, a.steps + 1):
            clean = torch.from_numpy(data[rng.choice(ids, 128)])
            obs = clean.clone()
            # Train on sustained outages and both edges of a long disconnect.
            side = torch.randint(3, (len(clean), 1))
            edge = torch.randint(1, 10, (len(clean), 1))
            ticks = torch.arange(10)
            missing = (side == 0) | ((side == 1) & (ticks < edge)) | ((side == 2) & (ticks >= edge))
            obs[:, :, 31:] = obs[:, :, 31:].masked_fill(missing[:, :, None], 0)
            actual_missing += int(missing.sum())
            with torch.no_grad():
                target = teacher(clean.flatten(1))
            completed = model.sensors(obs.flatten(1))
            student = teacher(completed)
            error = (student - target) / scale
            imitation = F.smooth_l1_loss(error, torch.zeros_like(error))
            ankle_error = (completed.reshape_as(clean)[:, :, 31:] - clean[:, :, 31:])[missing]
            position = ankle_error[:, :6] / 0.14
            axes = ankle_error[:, 6:] / 0.18
            geometry = F.smooth_l1_loss(position, torch.zeros_like(position)) + F.smooth_l1_loss(
                axes, torch.zeros_like(axes)
            )
            loss = imitation + 0.1 * geometry
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([model.weights, model.bias], 1, error_if_nonfinite=True)
            optim.step()
            if step % 25 == 0 or step == a.steps:
                run.log(
                    dict(
                        update=step,
                        imitation=float(imitation.detach()),
                        geometry=float(geometry.detach()),
                        bilateral_missing_samples=actual_missing,
                    )
                )
        state.update(weights=model.weights.detach(), bias=model.bias.detach())
        torch.save(state, a.output / "tracker.pt")
        write(
            a.output / "complete.json",
            dict(
                steps=a.steps,
                windows=128 * a.steps,
                missing_samples=actual_missing,
                data_sha256=receipt["inputs"],
                source_sha256=receipt["checkpoint_sha256"],
                training_people=sorted(subjects),
                checkpoint_sha256=digest(a.output / "tracker.pt"),
                wandb=run.url,
                independent_test_used=False,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "cache", "pairs", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    args = p.parse_args()
    if args.steps < 1:
        p.error("Expected at least one training update")
    train(args)
