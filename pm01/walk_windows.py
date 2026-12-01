"""Retarget disjoint windows from the full recipe's training walking recordings."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import os
from pathlib import Path
import sys


def new_starts(frame_count, occupied, limit):
    """Select windows throughout each recording, including a 30-frame IK warm-up."""
    width = 331
    gaps = []
    end = 0
    for lo, hi in sorted(occupied):
        if lo > end:
            gaps.append((end, lo))
        end = max(end, hi)
    gaps.append((end, frame_count))
    starts = []
    while len(starts) < limit:
        if not gaps:
            break
        lo, hi = max(gaps, key=lambda gap: (gap[1] - gap[0], -gap[0]))
        if hi - lo < width:
            break
        gaps.remove((lo, hi))
        first = (hi + lo - width) // 2
        starts.append(first + 30)
        gaps.extend(((lo, first), (first + width, hi)))
    return sorted(starts)


def candidates(index, manifest, limit):
    from pm01.paths import DATA, digest

    used = defaultdict(list)
    train = {}
    for row in index:
        source = row["source"]
        if source.startswith("walk") and source.endswith(".bvh"):
            used[source].append(int(row["start_frame"]))
    for row in manifest["clips"]:
        if row["split"] == "train" and row["source"].endswith(".bvh") and row["key"].startswith("walk"):
            train[row["source"]] = row
    heldout = {r["subject"] for r in index if r["split"] in ("validation", "test")}
    rows = []
    for source, template in sorted(train.items()):
        if template["subject"] in heldout:
            raise ValueError(f"Walking source crosses the subject split: {source}")
        path = DATA / "raw" / source
        if digest(path) != template["sha256"]:
            raise ValueError(f"Walking source hash changed: {source}")
        with path.open() as f:
            frames = int(next(line for line in f if line.startswith("Frames:")).split()[1])
        occupied = [(max(0, start - 30), start + 301) for start in used[source]]
        for start in new_starts(frames, occupied, limit):
            rows.append(dict(template, key=f"{path.stem}_extra_window_{start}", start_frame=str(start)))
    return rows


def convert_window(args):
    import joblib
    from pm01.motions import lafan_clip
    from pm01.multimotion_audit import MotionAudit
    from pm01.paths import digest, read, write

    row, folder, inputs = args
    target = folder / (row["key"] + ".pkl")
    receipt = target.with_suffix(".json")
    if receipt.exists():
        old = read(receipt)
        if old["row"] == row and old["conversion"] == inputs:
            if not old["accepted"] or (target.is_file() and old["sha256"] == digest(target)):
                return old
    item = lafan_clip(row)
    score = MotionAudit().check(item)
    if item["fps"] != 50 or len(item["dof"]) != 499:
        raise ValueError(f"Unexpected retargeted duration or frequency: {row['key']}")
    if score["accepted"]:
        tmp = target.with_suffix(".tmp")
        joblib.dump(item, tmp)
        tmp.replace(target)
        score["sha256"] = digest(target)
    score.update(row=row, conversion=inputs)
    write(receipt, score)
    return score


def prepare(out, workers, limit):
    from pm01.paths import ASSETS, CONFIG, DATA, GMR, PACKAGE, digest, read, write

    sys.path.insert(0, str(GMR))
    index = list(csv.DictReader((CONFIG / "motions.tsv").read_text().splitlines(), delimiter="\t"))
    manifest = read(DATA / "manifest.json")
    base = read(DATA.parent / "prepared.json")
    if digest(DATA / "manifest.json") != base["data/manifest.json"]:
        raise ValueError("Original training and validation manifest changed")
    rows = candidates(index, manifest, limit)
    if not rows:
        raise ValueError("No unused training windows")
    inputs = {p.name: digest(p) for p in (
        PACKAGE / "motions.py", PACKAGE / "bones_retarget.py", PACKAGE / "multimotion_audit.py",
        PACKAGE / "retarget_limits.py", CONFIG / "lafan_edu.json", CONFIG / "mink-limits.patch",
        DATA / "floor.xml", DATA / "initial.npy", ASSETS / "pm01_edu.xml",
        GMR / "general_motion_retargeting/motion_retarget.py",
    )}
    plan = dict(parent_manifest=base["data/manifest.json"], candidates=rows, conversion=inputs)
    if (out / "plan.json").exists() and read(out / "plan.json") != plan:
        raise ValueError("Use a new directory for a different source or selection")
    write(out / "plan.json", plan)
    folder = out / "clips"
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(convert_window, [(row, folder, inputs) for row in rows]))
    accepted = [dict(row=r["row"], sha256=r["sha256"]) for r in results if r["accepted"]]
    write(out / "windows.json", dict(plan_sha256=digest(out / "plan.json"), accepted=accepted,
          rejected={r["row"]["key"]:r["rejection_reasons"] for r in results if not r["accepted"]}))
    print(f"{len(accepted)}/{len(rows)} new walking windows passed the 50 Hz checks", flush=True)


def build_library(out):
    import joblib
    from pm01.paths import DATA, digest, read, write

    base = read(DATA.parent / "prepared.json")
    windows = read(out / "windows.json")
    original = read(DATA / "manifest.json")
    new_sources = defaultdict(list)
    for item in windows["accepted"]:
        new_sources[item["row"]["source"]].append(item)
    spec = dict(parent=base, windows_sha256=digest(out / "windows.json"))
    receipt = out / "extension.json"
    if receipt.exists():
        previous = read(receipt)
        if previous["inputs"] != spec:
            raise ValueError("Walking extension already exists for different inputs")
        if all(digest(out / k) == v for k, v in previous["files"].items()):
            return
    if not new_sources or digest(DATA / "train.pkl") != base["data/train.pkl"]:
        raise ValueError("Need accepted windows and the original training library")
    records = [dict(r) for r in original["clips"]]
    library = joblib.load(DATA / "train.pkl", mmap_mode="r")
    old_mass = defaultdict(float)
    for row in records:
        if row["split"] == "train" and row["source"] in new_sources:
            old_mass[row["source"]] += row["weight"]
            row["weight"] *= 0.5
    for source, items in new_sources.items():
        if source not in old_mass:
            raise ValueError(f"Extra walking source outside the training split: {source}")
        for item in items:
            row = dict(item["row"], weight=0.5 * old_mass[source] / len(items))
            key = row["key"]
            path = out / "clips" / (key + ".pkl")
            if key in library or row["split"] != "train" or digest(path) != item["sha256"]:
                raise ValueError(f"Invalid extra walking clip: {key}")
            library[key] = joblib.load(path)
            records.append(row)
    old_keys = {r["key"] for r in original["clips"] if r["split"] == "train"}
    new_keys = {r["key"] for r in records if r["split"] == "train"}
    if set(library) != new_keys or len(new_keys - old_keys) != len(windows["accepted"]):
        raise ValueError("Expanded training library does not match its manifest")
    tmp = out / "train.pkl.tmp"
    joblib.dump(library, tmp)
    tmp.replace(out / "train.pkl")
    write(out / "manifest.json", dict(original, clips=records))
    write(receipt, dict(inputs=spec, files={k:digest(out / k) for k in ("train.pkl","manifest.json")}))


def score_windows(out, checkpoint, workers, offline):
    import joblib
    import wandb
    from pm01.paths import digest, read, write
    from pm01.teacher_validation import score_policy

    windows = read(out / "windows.json")["accepted"]
    target = out / "parent-sdk.json"
    parent_sha = digest(checkpoint)
    windows_sha = digest(out / "windows.json")
    if target.exists():
        old = read(target)
        if (old["parent_sha256"], old["windows_sha256"]) != (parent_sha, windows_sha):
            raise ValueError("Existing SDK scores refer to different inputs")
        return
    clips = {}
    for item in windows:
        key = item["row"]["key"]
        path = out / "clips" / (key + ".pkl")
        if digest(path) != item["sha256"]:
            raise ValueError(f"Walking clip changed before SDK evaluation: {key}")
        clips[key] = joblib.load(path)
    keys = sorted(clips)
    width = min(workers, len(keys))
    chunks = [{k:clips[k] for k in keys[i::width]} for i in range(width)]
    with wandb.init(project="GEAR_SONIC_PM01_EDU", group=os.getenv("PM01_GROUP"),
                    name="Extra training walking windows in the SDK", dir=str(out),
                    mode="disabled" if offline else "online") as run:
        parts = joblib.Parallel(n_jobs=width)(
            joblib.delayed(score_policy)(checkpoint, chunk) for chunk in chunks
        )
        rows = [r for chunk in parts for r in chunk]
        if len(rows) != 12 * len(keys) or digest(checkpoint) != parent_sha:
            raise ValueError("Unexpected SDK walking panel or checkpoint change")
        write(target, dict(parent_sha256=parent_sha, windows_sha256=windows_sha, cases=rows, wandb=run.url))
        run.summary.update({"cases": len(rows), "completed": sum(r["completed"] for r in rows)})
        if not offline:
            run.save(str(target), base_path=str(out), policy="now")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-source", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate all accepted new training windows with this teacher")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    if min(args.workers, args.per_source) < 1 or out.is_relative_to(work) or work.is_relative_to(out):
        parser.error("Use separate directories and positive worker and window counts")
    os.environ["PM01_WORK"] = str(work)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(out, args.workers, args.per_source)
        build_library(out)
        if args.checkpoint:
            score_windows(out, args.checkpoint.resolve(), args.workers, args.no_wandb)


if __name__ == "__main__":
    main()
