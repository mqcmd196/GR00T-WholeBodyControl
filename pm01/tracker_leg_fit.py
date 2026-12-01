"""Fit the VR encoder's leg inputs from a causal headset and hand history on training subjects."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np


class TrackerLegFit:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.center, self.scale, self.weights, self.offset, self.low, self.high = (
                data[name] for name in ("center", "scale", "weights", "offset", "low", "high")
            )
        if (self.weights.shape != (310, 240)
                or self.center.shape != (310,) or self.scale.shape != (310,)):
            raise ValueError("Unexpected tracker history or leg fit dimensions")
        if any(v.shape != (240,) for v in (self.offset, self.low, self.high)):
            raise ValueError("Expected 10 samples of 12 leg angles and speeds")
        if (self.scale <= 0).any() or (self.low > self.high).any() or not all(
            np.isfinite(v).all() for v in (self.center, self.scale, self.weights, self.offset, self.low, self.high)
        ):
            raise ValueError("Invalid leg fit parameters")

    def predict(self, history):
        y = ((history - self.center) / self.scale) @ self.weights + self.offset
        return np.clip(y, self.low, self.high).reshape(2, 10, 12)


def fit(a):
    import joblib
    import mujoco
    import wandb

    from pm01.bones_retarget import G1_XML, load_csv
    from pm01.headset import recording
    from pm01.modalities import vr_from_g1
    from pm01.paths import CONFIG, digest, write

    train = joblib.load(a.library, mmap_mode="r")
    with (CONFIG / "motions.tsv").open() as stream:
        rows = [
            r for r in csv.DictReader(stream, delimiter="\t")
            if r["split"] == "train" and r["key"] in train and r["source"].endswith(".csv")
        ]
    if len(rows) < a.clips:
        raise ValueError(f"Requested {a.clips} paired training clips, found {len(rows)}")
    rng = np.random.default_rng(a.seed)
    model = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [model.joint(i).name for i in range(1, model.njnt)]
    chosen = [rows[i] for i in rng.permutation(len(rows))[:a.clips]]
    features, targets, sampled = [], [], 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=a.project,
        group=os.environ.get("PM01_GROUP"),
        name="three-tracker-leg-fit",
        mode="disabled" if a.no_wandb else "online",
        dir=str(a.output.parent),
    ) as run:
        for i, row in enumerate(chosen, 1):
            path = a.bones / row["source"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Training CSV changed: {row['key']}")
            q, _ = load_csv(path, names)
            virtual = vr_from_g1(q, model)
            idx = rng.choice(len(q), min(len(q), a.frames), replace=False)
            features.append(recording(q, virtual)[idx])
            angles = virtual["lower_q"][idx].reshape(len(idx), -1)
            velocities = virtual["lower_dq"][idx].reshape(len(idx), -1)
            targets.append(np.concatenate((angles, velocities), axis=1))
            sampled += len(idx)
            if i % 32 == 0 or i == len(chosen):
                run.log(dict(train_clips=i, sampled_frames=sampled))
        x, y = np.concatenate(features).astype("d"), np.concatenate(targets)
        center, scale, offset = x.mean(0), np.maximum(x.std(0), 1e-4), y.mean(0)
        x = (x - center) / scale
        gram = x.T @ x
        gram[np.diag_indices_from(gram)] += len(x) * a.ridge
        weights = np.linalg.solve(gram, x.T @ (y - offset))
        tmp = a.output.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f, weights=weights.astype("f"), center=center.astype("f"), scale=scale.astype("f"),
                offset=offset.astype("f"), low=y.min(0).astype("f"), high=y.max(0).astype("f"),
            )
        tmp.replace(a.output)
        TrackerLegFit(a.output)
        receipt = a.output.with_suffix(".json")
        write(receipt, dict(
            model_sha256=digest(a.output), library_split="train", ridge=a.ridge, seed=a.seed,
            frames=sampled, train_keys=[r["key"] for r in chosen],
            train_subjects=sorted({r["subject"] for r in chosen}), wandb=run.url,
        ))
        if not a.no_wandb:
            for p in (receipt, a.output):
                run.save(str(p.resolve()), base_path=str(p.resolve().parent), policy="now")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "library", "bones", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--clips", type=int, default=256)
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--ridge", type=float, default=0.01)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if min(a.frames, a.clips) < 1 or not np.isfinite(a.ridge) or a.ridge <= 0:
        p.error("Positive clip count, frame count and finite positive ridge penalty required")
    if a.output.suffix != ".npz":
        p.error("--output must end in .npz")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    fit(a)


if __name__ == "__main__":
    main()
