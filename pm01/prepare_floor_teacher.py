"""Prepare a direct-reference teacher to practice complete floor-to-standing transitions."""

import argparse
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


def floor_span(item):
    """Keep the last low pose before a sustained standing interval, including its approach and hold."""
    if item["fps"] != 50:
        raise ValueError("Expected 50 Hz floor poses")
    z = item["root_trans_offset"][:, 2]
    quat = item["root_rot"]
    zz = 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    up = (z > 0.65) & (zz > 0.85)
    for i in np.flatnonzero(up & ~np.r_[False, up[:-1]]):
        low = np.flatnonzero(z[:i] < 0.45)
        if low.size and np.count_nonzero(up[i : i + 25]) == 25:
            start = max(0, int(low[-1]) - 50)
            end = min(len(z), i + 65)
            return start, int(end)
    return None


def prepare(a):
    dest = a.output.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".floor-teacher-") as folder:
        out = Path(folder) / "prepared"
        prepare_library(a, out)
        out.rename(dest)


def prepare_library(a, out):
    parent = a.contact_run.resolve()
    data = joblib.load(parent / "data/train.pkl", mmap_mode="r")
    meta = read(parent / "data/manifest.json")
    train_rows = {r["key"]: r for r in meta["clips"] if r["split"] == "train"}
    if set(train_rows) != set(data):
        raise ValueError("Expected a training-only library")
    contact = read(parent / "contact.json")
    windows = sorted(k for k, v in contact["family"].items() if v == 2)
    captured = read(a.witnesses)["accepted"]
    if not captured or any(
        r["split"] != "train" or r["family"] != "floor" or r["source_key"] not in train_rows for r in captured
    ):
        raise ValueError("Expected physical floor demonstrations from training recordings")
    ck = torch.load(a.policy, weights_only=True, map_location="cpu", mmap=True)
    if not {"policy", "optimizer", "critic", "scheduler", "updates"} <= ck.keys() or not ck["updates"]:
        raise ValueError("Expected a complete direct teacher training state")
    from pm01.models import build

    build(False).load_state_dict(ck["policy"], strict=True)
    cfg = OmegaConf.load(a.config)
    if cfg.algo.config.actor.backbone._target_ != "pm01.direct_teacher.DirectTeacher":
        raise ValueError("Expected the PM01 direct teacher recipe")
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("assets", "sources"):
        (out / sub).symlink_to((parent / sub).resolve(strict=True), target_is_directory=True)
    for sub in ("teacher", "data"):
        (out / sub).mkdir()
    rng = np.random.default_rng(1352026)
    keep = sorted(
        k
        for k in train_rows
        if k not in contact["family"]
        and k.lower().startswith(("walk", "crouch", "cellphone", "dance", "stand", "sitting", "pickup", "reach"))
    )
    anchors = sorted(rng.choice(keep, 48, replace=False))
    library = {str(k): data[k] for k in anchors}
    groups = {k: "other" for k in anchors}
    sources = {k: dict(source=train_rows[k]["source"]) for k in anchors}
    audit = MotionAudit()
    candidates = [(k, data[k], "recording", k) for k in windows]
    for r in captured:
        f = Path(r["path"])
        if digest(f) != r["sha256"] or not r["geometry"]["accepted"]:
            raise ValueError("Changed or rejected witnessed floor reference")
        candidates.append((r["key"], joblib.load(f), "witness", r["source_key"]))
    for k, item, group, origin in candidates:
        span = floor_span(item)
        if span is None:
            continue
        n = len(item["dof"])
        lo, hi = span
        cropped = {
            name: v[lo:hi].copy() if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v
            for name, v in item.items()
        }
        geometry = audit.check(cropped)
        if geometry["accepted"]:
            if k in library:
                raise ValueError("Duplicate floor training key")
            library[k] = cropped
            sources[k] = dict(
                source=train_rows[origin]["source"], source_key=origin, frames=[lo, hi], geometry=geometry
            )
            groups[k] = group
    mass = {"other": 0.15, "recording": 0.65, "witness": 0.2}
    counts = {g: sum(v == g for v in groups.values()) for g in mass}
    if min(counts.values()) < 1 or counts["recording"] < 3:
        raise ValueError("Insufficient checked floor-to-standing recordings")
    held_sources = {r["source"] for r in meta["clips"] if r["split"] != "train"}
    if held_sources & {r["source"] for r in sources.values()}:
        raise ValueError("Training and held recordings overlap")
    joblib.dump(library, out / "data/train.pkl")
    rows = [
        dict(key=k, split="train", source=sources[k]["source"], weight=mass[g] / counts[g], group=g)
        for k, g in groups.items()
    ]
    write(out / "data/manifest.json", dict(clips=rows))
    targets = sorted(k for k, g in groups.items() if g != "other")
    sdk_inputs = out / "sdk-training-input"
    sdk_inputs.mkdir()
    panel = []
    for key in targets:
        path = sdk_inputs / (key + ".pkl")
        joblib.dump(library[key], path)
        panel.append(dict(key=key, family="floor", split="train", group=groups[key],
                          path=str(a.output.resolve() / path.relative_to(out)), sha256=digest(path),
                          source=sources[key]["source"]))
    write(out / "training-panel.json", dict(motions=panel))
    write(out / "daily.json", dict(new_activities=targets))
    write(
        out / "contact.json",
        dict(family={k: 2 for k in targets}, sole_corners=contact["sole_corners"], pre_takeoff=True),
    )
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.ActivityCallback"
    cfg.manager_env.rewards.tracking_body_pos.func = "pm01.contact_reward:contact_tracking"
    cfg.seed = 3274301
    cfg.algo.config.num_learning_iterations = a.steps
    OmegaConf.save(cfg, out / "teacher/train.yaml")
    # Preserve Adam and scheduler. Trial checkpoints use local update numbers on this new training mixture.
    torch.save({**ck, "updates": 0}, out / "teacher/initial.pt")
    os.link(out / "teacher/initial.pt", out / "teacher/last.pt")
    write(
        out / "inputs.json",
        dict(
            parent_sha256=digest(a.policy),
            parent_update=ck["updates"],
            config_sha256=digest(a.config),
            witnesses_sha256=digest(a.witnesses),
            train_sha256=digest(out / "data/train.pkl"),
            parent_manifest_sha256=digest(parent / "data/manifest.json"),
            sources=sources,
            groups=counts,
            mass=mass,
            steps=a.steps,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("output", "contact-run", "witnesses", "policy", "config"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--steps", type=int, default=3600)
    a = p.parse_args()
    if a.steps < 1:
        p.error("Positive training length required")
    prepare(a)
