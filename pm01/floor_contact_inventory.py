"""Extract training windows where the elbow, hip or torso is close to the floor before standing."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from pm01.floor_support_windows import sustained_standing_onsets
from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


def support_group(body):
    if "ELBOW" in body:
        return "elbow"
    if body == "LINK_BASE" or "HIP_ROLL" in body or "WAIST" in body:
        return "hip_or_torso"
    return None


def supported_windows(motion, audit, geometry_ids):
    """Keep the closest supported low pose per body group and training clip."""
    pelvis = motion["root_trans_offset"][:, 2]
    best = {}
    crossings = 0
    for stand in sustained_standing_onsets(motion):
        frames = np.arange(max(0, stand - 150), stand, 5)
        frames = frames[pelvis[frames] < 0.45]
        if not len(frames):
            continue
        crossings += 1
        poses = np.concatenate([motion[k][frames] for k in ("root_trans_offset", "root_rot", "dof")], axis=1)
        heights = audit.floor_heights(poses)
        lowest = heights.min(axis=1)
        for name, ids in geometry_ids.items():
            height = heights[:, ids].min(axis=1)
            gap = height - lowest
            for i in np.flatnonzero((gap <= 0.015) & (abs(height) <= 0.015)):
                candidate = (float(abs(height[i]) + gap[i]), int(frames[i]), min(stand + 65, len(pelvis)))
                if name not in best or candidate < best[name]:
                    best[name] = candidate
    return crossings, {name: (start, end) for name, (_, start, end) in best.items()}


def training_motions(args):
    catalog = read(args.manifest)["clips"]
    held = [r for r in catalog if r["split"] != "train"]
    held_sources = {r["source"] for r in held}
    held_hashes = {r["sha256"] for r in held}
    held_people = {r["subject"] for r in held if r["source"].endswith(".csv")}
    rows = {r["key"]: r for r in catalog if r["split"] == "train"}
    motions = joblib.load(args.library, mmap_mode="r")
    if len(rows) != sum(r["split"] == "train" for r in catalog) or rows.keys() != motions.keys():
        raise ValueError("Training library and catalog keys must agree and be unique")
    if args.floor_library:
        recordings = joblib.load(args.floor_library, mmap_mode="r")
        subjects = {r["source"]: r["subject"] for r in rows.values()}
        seen = set()
        for row in read(args.floor_manifest)["clips"]:
            if row.get("group") != "recording":
                continue
            key = row["key"]
            if key in seen or row["split"] != "train" or key not in recordings:
                raise ValueError(f"Invalid supplemental training recording {key}")
            seen.add(key)
            if key in rows:
                if rows[key]["source"] != row["source"]:
                    raise ValueError(f"Conflicting source for registered recording {key}")
                continue
            rows[key] = {**row, "subject": row.get("subject") or subjects.get(row["source"])}
            motions[key] = recordings[key]
    for key, row in rows.items():
        if (row["split"] != "train" or row["source"] in held_sources or row.get("sha256") in held_hashes
                or (row["source"].endswith(".csv") and row["subject"] in held_people)):
            raise ValueError(f"Motion {key} overlaps the held-out data")
        if Path(key).name != key or key in ("", ".", ".."):
            raise ValueError(f"Invalid motion key {key}")
        yield row, motions[key]


def prepare(args, stage):
    audit = MotionAudit()
    ids = {"elbow": [], "hip_or_torso": []}
    for i, body in enumerate(audit.model.geom_bodyid):
        group = support_group(audit.model.body(body).name)
        if body and audit.model.geom_contype[i] and group:
            ids[group].append(i)
    if not all(ids.values()):
        raise ValueError("Missing PM01 upper-body collision geometry")
    counts = Counter()
    geometry, panel = {}, []
    for row, motion in training_motions(args):
        if motion["fps"] != 50:
            counts["other_fps"] += 1
            continue
        counts["at_50hz"] += 1
        crossings, windows = supported_windows(motion, audit, ids)
        counts["low_to_stand_crossings"] += crossings
        for group, (start, end) in windows.items():
            key = f"{group}_{row['key']}_{start}"
            span = {k: v[start:end].copy() for k, v in motion.items()
                    if k in ("dof", "root_rot", "root_trans_offset", "pose_aa")}
            span["fps"] = 50
            geometry[key] = audit.check(span)
            if not geometry[key]["accepted"]:
                continue
            path = stage / (key + ".pkl")
            joblib.dump(span, path)
            panel.append(dict(key=key, original_key=row["key"], family="floor", split="train",
                              source=row["source"], subject=row.get("subject"), target_support=group,
                              frames=[start, end], sha256=digest(path), path=str(args.output.resolve() / path.name)))
    files = {name: digest(getattr(args, name)) for name in ("library", "manifest", "floor_library", "floor_manifest")
             if getattr(args, name)}
    write(stage / "geometry.json", geometry)
    write(stage / "motions.json", dict(motions=panel, counts=dict(counts), inputs=files,
                                        geometry_candidates=len(geometry), independent_test_used=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "manifest", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--floor-library", type=Path, help="Include additional registered training floor recordings")
    parser.add_argument("--floor-manifest", type=Path)
    args = parser.parse_args()
    if bool(args.floor_library) != bool(args.floor_manifest):
        parser.error("Supply both the additional floor library and its manifest")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "staged"
        stage.mkdir()
        prepare(args, stage)
        stage.rename(args.output)
