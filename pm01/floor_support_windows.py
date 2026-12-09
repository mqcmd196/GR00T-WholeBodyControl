"""Find low-to-standing reference windows in the verified training recordings for SDK replay."""

import argparse
import csv
from pathlib import Path
import tempfile

import joblib
import numpy as np

from pm01.multimotion_audit import MotionAudit
from pm01.paths import CONFIG, digest, read, write


def sustained_standing_onsets(motion):
    """Yield starts of upright intervals lasting at least half a second."""
    if motion["fps"] != 50:
        raise ValueError("Expected a 50 Hz training recording")
    height = motion["root_trans_offset"][:, 2]
    if len(height) < 26:
        return
    quat = motion["root_rot"]
    upright = (height > 0.65) & (1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2) > 0.85)
    for stand in np.flatnonzero(upright & ~np.r_[False, upright[:-1]]):
        if stand == 0 or stand + 25 > len(height) or not upright[stand : stand + 25].all():
            continue
        yield int(stand)


def lowest_start(motion):
    height = motion["root_trans_offset"][:, 2]
    for stand in sustained_standing_onsets(motion):
        lo = max(0, int(stand) - 150)
        start = lo + int(np.argmin(height[lo:stand]))
        if height[start] < 0.45:
            return start, min(len(height), int(stand + 65))
    return None


def prepare(args, output):
    with (CONFIG / "motions.tsv").open() as stream:
        catalog = list(csv.DictReader(stream, delimiter="\t"))
    held = [r for r in catalog if r["split"] != "train"]
    held_recordings = {r["sha256"] for r in held} | {r["source"] for r in held}
    held_people = {r["subject"] for r in held if r["source"].endswith(".csv")}
    train = {r["key"]: r for r in catalog if r["split"] == "train"}
    full = joblib.load(args.library, mmap_mode="r")
    rows = [r for r in read(args.manifest)["clips"] if r["split"] == "train"]
    if len(rows) != len(full) or {r["key"] for r in rows} != set(full):
        raise ValueError("Expected exactly the training split in the motion library")
    parents = [r for r in read(args.recorded_floor)["motions"]]
    audit = MotionAudit()
    geometry, motions = {}, []
    scanned = {"bones": 0, "recorded_floor": 0}

    def capture(row, item, group):
        key = row["key"]
        scanned[group] += 1
        span = lowest_start(item)
        if span is None:
            return
        start, end = span
        n = len(item["dof"])
        clip = {
            k: v[start:end].copy() if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v
            for k, v in item.items()
        }
        check = audit.check(clip)
        identifier = group + "_" + key
        geometry[identifier] = check
        if not check["accepted"]:
            return
        name = identifier + ".pkl"
        joblib.dump(clip, output / name)
        motions.append(
            dict(
                key=identifier,
                origin_key=key,
                group=group,
                split="train",
                family="floor",
                path=str(args.output.resolve() / name),
                sha256=digest(output / name),
                frames=[start, end],
                source=row.get("source"),
                subject=row.get("subject"),
                source_sha256=row["sha256"],
            )
        )

    for row in rows:
        if not row["source"].endswith(".csv"):
            continue
        k = row["key"]
        r = train.get(k)
        if (
            not r
            or any(row[f] != r[f] for f in ("subject", "source", "sha256"))
            or r["subject"] in held_people
            or r["sha256"] in held_recordings
            or r["source"] in held_recordings
        ):
            raise ValueError(f"Unverified or overlapping recording {k}")
        capture(row, full[k], "bones")
    used = set()
    for row in parents:
        k = row["key"]
        path = Path(row["path"])
        if k in used or row["split"] != "train" or row["family"] != "floor" or digest(path) != row["sha256"]:
            raise ValueError(f"Invalid training floor source {k}")
        used.add(k)
        item = joblib.load(path)
        capture(row, item if "fps" in item else item[k], "recorded_floor")
    write(output / "geometry.json", geometry)
    write(
        output / "motions.json",
        dict(
            scanner="lowest pelvis in the 150 ticks before the first sustained upright interval with a low start",
            registered_sources_scanned=scanned,
            library_sha256=digest(args.library),
            source_manifest_sha256=digest(args.manifest),
            floor_plan_sha256=digest(args.recorded_floor),
            independent_test_used=False,
            motions=motions,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("library", "manifest", "recorded-floor", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    a = parser.parse_args()
    target = a.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        prepared = Path(tmp) / "prepared"
        prepared.mkdir()
        prepare(a, prepared)
        prepared.rename(target)
