"""Extend a SONIC training library with simulated landings and floor-to-standing recordings."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from omegaconf import OmegaConf

from pm01.paths import digest, read, write


def prepare(a):
    parent = a.parent.resolve()
    out = a.output.resolve()
    if a.steps < 1:
        raise ValueError("Expected a positive training length")
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for name in ("assets", "sources", "distill"):
        (out / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
    for name in ("finetune", "data"):
        (out / name).mkdir()
    data = joblib.load(parent / "data/train.pkl", mmap_mode="r")
    manifest = read(parent / "data/manifest.json")
    rows = manifest["clips"]
    names = {r["key"] for r in rows}
    held = {r["source"] for r in rows if r["split"] != "train"}
    spec = read(parent / "contact.json")
    groups = spec["family"]
    lineage = {}
    certified = read(a.witnesses)["accepted"]
    floor = read(a.windows)
    if set(floor["inputs"]) & held:
        raise ValueError("A floor recording belongs to an evaluation split")
    for row, kind in [(r, 2) for r in floor["accepted"]] + [
        (r, 1 if r["family"] == "hop" else 2) for r in certified
    ]:
        k = row["key"]
        path = Path(row["path"])
        src = row.get("source_key", row.get("source"))
        if k in names or row["split"] != "train" or digest(path) != row["sha256"]:
            raise ValueError("Unexpected contact training input " + k)
        if "source_key" in row and src not in data:
            raise ValueError("Witness was not extracted from training")
        item = joblib.load(path)
        if item["fps"] != 50 or not np.isfinite(item["dof"]).all():
            raise ValueError("Invalid sampled motion " + k)
        data[k] = item
        rows.append(
            dict(
                key=k,
                source=src,
                split="train",
                start_frame="0",
                weight=1.0,
                subject=row.get("subject", "training-witness"),
            )
        )
        names.add(k)
        groups[k] = kind
        lineage[k] = dict(source=src, sha256=row["sha256"], measured="source_key" in row)
    if not lineage or not any(r["measured"] for r in lineage.values()):
        raise ValueError("No measured training witnesses")
    train = [r for r in rows if r["split"] == "train"]
    ids = {
        k: (3 if k in lineage and lineage[k]["measured"] and groups[k] == 1 else groups.get(k, 0)) for k in data
    }
    # Sample demonstrations by clip within target families; preserve the relative distribution of other recordings.
    portions = (0.48, 0.20, 0.25, 0.07)
    weights = {r["key"]: (r["weight"] if ids[r["key"]] == 0 else 1.0) for r in train}
    for i, p in enumerate(portions):
        selected = [r for r in train if ids[r["key"]] == i]
        denom = sum(weights[r["key"]] for r in selected)
        if denom <= 0:
            raise ValueError(f"Missing contact group {i}")
        for r in selected:
            r["weight"] = p * weights[r["key"]] / denom
    if abs(sum(r["weight"] for r in train) - 1) > 1e-7 or set(weights) != set(data):
        raise ValueError("Invalid training sampler")
    joblib.dump(data, out / "data/train.pkl")
    write(out / "data/manifest.json", manifest)
    write(
        out / "contact.json",
        dict(
            **{k: v for k, v in spec.items() if k not in ("steps", "sampling_mass")},
            pre_takeoff=True,
            added=lineage,
            sampling_mass=portions,
            steps=a.steps,
        ),
    )
    write(out / "daily.json", dict(decoder_scope="all", retention_weight=0.25, new_activities=sorted(groups)))
    cfg = OmegaConf.load(parent / "finetune/train.yaml")
    cfg.seed = 20261204
    cfg.algo.config.num_learning_iterations = a.steps
    for k in ("actor_learning_rate", "adaptive_lr_min", "adaptive_lr_max"):
        setattr(cfg.algo.config, k, 1.2e-5)
    OmegaConf.save(cfg, out / "finetune/train.yaml")
    write(
        out / "inputs.json",
        dict(
            parent=digest(parent / "distill/last.pt"),
            library=digest(out / "data/train.pkl"),
            manifest=digest(out / "data/manifest.json"),
            witnesses=digest(a.witnesses),
            windows=digest(a.windows),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("parent", "witnesses", "windows", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--steps", type=int, default=2400)
    prepare(p.parse_args())
