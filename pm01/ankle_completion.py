"""Infer missing ankle measurements from a short head-and-hand window in PM01 SIM."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pm01.headset_reference import ReferenceFit
from pm01.paths import CONFIG, digest, read, write


def design(x, center, scale, projection, phase):
    h = ((x - center) / scale).clamp(-6, 6)
    return torch.cat((h, torch.cos(h @ projection + phase)), dim=-1)


class CompletedAnkles(nn.Module):
    command = staticmethod(ReferenceFit.command)

    def __init__(self, parent, state):
        super().__init__()
        if not parent.ankles or not np.array_equal(parent.offsets, np.arange(-24, 4, 3)):
            raise ValueError("Expected the five-tracker model with 60 ms preview")
        if parent.command is not self.command:
            raise ValueError("Expected an estimator of robot reference tokens")
        self.parent, self.offsets, self.ankles = parent, parent.offsets, True
        for k in ("center", "scale", "projection", "phase", "weights", "bias"):
            self.register_buffer(k, state[k])

    def sensors(self, x):
        observed = x.reshape(-1, 10, 49)
        missing = (observed[:, :, 37:] == 0).all(dim=-1)
        use = missing.any(dim=-1)
        if not use.any():
            return x
        frames = observed[use]
        h = design(frames[:, :, :31].flatten(1), self.center, self.scale, self.projection, self.phase)
        predicted = (h @ self.weights + self.bias).reshape(-1, 10, 18)
        # Project the predicted columns onto orthogonal unit axes before using them as sensor features.
        axes = predicted[:, :, 6:].reshape(-1, 10, 2, 3, 2)
        u = F.normalize(axes[..., 0], dim=-1)
        v = axes[..., 1] - u * (u * axes[..., 1]).sum(-1, keepdim=True)
        axes = torch.stack((u, F.normalize(v, dim=-1)), dim=-1)
        replacement = torch.cat((predicted[:, :, :6], axes.flatten(2)), dim=-1)
        completed = observed.clone()
        completed[use, :, 31:] = torch.where(missing[use, :, None], replacement, frames[:, :, 31:])
        return completed.flatten(1)

    def forward(self, x):
        return self.parent(self.sensors(x))


class SingleAnkleCompletion(CompletedAnkles):
    def sensors(self, x):
        observed = x.reshape(-1, 10, 49)
        missing = (observed[..., 37:].unflatten(-1, (2, 6)) == 0).all(-1)
        single = missing.sum(-1) == 1
        if not single.any():
            return x
        # The paired estimator predicts both ankles from the head and hands.
        # Keep the actual contralateral measurement and all frames outside the single-foot outage.
        masked = observed.clone()
        masked[..., 31:].masked_fill_(single[..., None], 0)
        predicted = super().sensors(masked.flatten(1)).reshape_as(observed)
        sides = missing & single[..., None]
        replace = torch.cat((sides.repeat_interleave(3, -1), sides.repeat_interleave(6, -1)), -1)
        output = observed.clone()
        output[..., 31:] = torch.where(replace, predicted[..., 31:], observed[..., 31:])
        return output.flatten(1)


@torch.inference_mode()
def fit(a):
    from pm01.headset_reference import load

    torch.set_num_threads(2)
    meta, pairs = read(a.cache / "complete.json"), read(a.pairs / "manifest.json")
    inputs = a.cache / "inputs.npy"
    if (
        meta["pairs"] != digest(a.pairs / "manifest.json")
        or meta["preview"] != 3
        or meta["inputs"] != digest(inputs)
        or pairs["held_hash_overlap"]
    ):
        raise ValueError("Expected verified, short-window training measurements")
    with (CONFIG / "motions.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    catalog = {r["key"]: r for r in rows if r["split"] == "train"}
    forbidden_people = set(pairs["held_subjects"]) | {r["subject"] for r in rows if r["split"] != "train"}
    forbidden_hash = {r["sha256"] for r in rows if r["split"] != "train" or r["subject"] in forbidden_people}
    people = [catalog[k]["subject"] for k in pairs["keys"]]
    if forbidden_people.intersection(people) or any(catalog[k]["sha256"] in forbidden_hash for k in pairs["keys"]):
        raise ValueError("Training and evaluation people or recordings overlap")
    rng = np.random.default_rng(739121)
    unique = sorted(set(people))
    calibration = set(rng.choice(unique, min(32, len(unique) // 4), replace=False))
    bounds = np.asarray(pairs.get("clip_offsets", np.arange(len(people) + 1) * 96))
    data = np.load(inputs, mmap_mode="r", allow_pickle=False)
    if bounds.shape != (len(people) + 1,) or bounds[0] or bounds[-1] != len(data) or data.shape[1:] != (10, 49):
        raise ValueError("Paired measurement windows and recording boundaries differ")
    mask = np.repeat([s in calibration for s in people], np.diff(bounds))
    train_ids = rng.choice(np.flatnonzero(~mask), min(80000, int((~mask).sum())), replace=False)
    cal_ids = rng.choice(np.flatnonzero(mask), min(8192, int(mask.sum())), replace=False)
    if not len(cal_ids):
        raise ValueError("Separate training people are required for calibration")
    rows = torch.from_numpy(data[train_ids])
    x, y = rows[:, :, :31].flatten(1), rows[:, :, 31:].flatten(1)
    center, scale = x.mean(0), x.std(0).clamp(min=0.03)
    projection = torch.tensor(rng.normal(scale=1 / np.sqrt(x.shape[1]), size=(x.shape[1], 512)), dtype=x.dtype)
    phase = torch.tensor(rng.uniform(0, 2 * np.pi, 512), dtype=x.dtype)
    h = design(x, center, scale, projection, phase)
    h_mean, y_mean = h.mean(0), y.mean(0)
    h = (h - h_mean).double()
    gram = h.T @ h
    gram.diagonal().add_(0.002 * len(h))
    weights = torch.linalg.solve(gram, h.T @ (y - y_mean).double()).float()
    state = dict(
        format="pm01-inferred-ankles-v1",
        order=pairs["order"],
        center=center,
        scale=scale,
        projection=projection,
        phase=phase,
        weights=weights,
        bias=y_mean - h_mean @ weights,
        parent=torch.load(a.parent, weights_only=True, map_location="cpu"),
        parent_sha256=digest(a.parent),
    )
    model = CompletedAnkles(load(a.parent), state)
    cal = torch.from_numpy(data[cal_ids])
    missing = cal.clone()
    missing[:, :, 31:] = 0
    inferred = torch.cat([model.sensors(block.flatten(1)) for block in missing.split(256)]).reshape_as(cal)

    def errors(estimated):
        diff = (estimated - cal[:, :, 31:]).square()
        return {
            "ankle_position_rmse_m": float(diff[:, :, :6].reshape(-1, 3).sum(-1).mean().sqrt()),
            "rotation_column_rmse": float(diff[:, :, 6:].mean().sqrt()),
        }

    a.output.mkdir(parents=True, exist_ok=False)
    torch.save(state, a.output / "tracker.pt")
    write(
        a.output / "fit.json",
        dict(
            train_frames=len(x),
            calibration_frames=len(cal_ids),
            training_people=sorted(set(people) - calibration),
            calibration_people=sorted(calibration),
            pairs=meta["pairs"],
            inputs=meta["inputs"],
            parent_sha256=state["parent_sha256"],
            constant=errors(y_mean.reshape(1, 10, 18)),
            predicted=errors(inferred[:, :, 31:]),
            checkpoint_sha256=digest(a.output / "tracker.pt"),
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("cache", "pairs", "parent"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument(
        "--single-ankle-from", type=Path, help="Reuse a fitted ankle predictor on single-foot outages"
    )
    args = parser.parse_args()
    training = (args.cache, args.pairs, args.parent)
    if args.single_ankle_from:
        if any(training):
            parser.error("Choose an existing fit or supply training inputs")
        state = torch.load(args.single_ankle_from, weights_only=True, map_location="cpu")
        if state["format"] != "pm01-inferred-ankles-v1":
            parser.error("Expected an existing fitted ankle completion model")
        args.output.mkdir(parents=True, exist_ok=False)
        torch.save({**state, "format": "pm01-single-ankle-fill-v1"}, args.output / "tracker.pt")
        write(args.output / "source.json", dict(sha256=digest(args.single_ankle_from)))
    else:
        if not all(training):
            parser.error("Fitting requires --cache, --pairs and --parent")
        fit(args)
