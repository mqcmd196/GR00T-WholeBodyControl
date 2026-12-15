"""Retarget full BONES lying-to-standing recordings and extract windows with upper-body support."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib

from pm01.bones_retarget import Retargeter, load_csv
from pm01.floor_contact_inventory import support_group, supported_windows
from pm01.paths import digest, read, write


def contact_group(body):
    if body == "LINK_TORSO_YAW":
        return "chest"
    return "shoulder" if "SHOULDER" in body else support_group(body)


@cache
def converter():
    return Retargeter()


EXERCISE_SPLITS = {"floor-exercise-train": "train", "floor-exercise-validation": "validation"}
ROLL_PROFILE = "floor-roll-train"


def select(inventory, profile="lying"):
    if profile not in ("lying", ROLL_PROFILE) and profile not in EXERCISE_SPLITS:
        raise ValueError(f"Unknown recording profile {profile}")
    people = {}
    rows = []
    seen = set()
    for r in inventory:
        subject = r["actor"]
        if people.setdefault(subject, r["split"]) != r["split"]:
            raise ValueError(f"Subject {subject} appears in multiple splits")
        if r["split"] not in ("train", "validation") or r["mirrored"] or not r["locally_available"]:
            continue
        take = r["take"].lower()
        if profile == ROLL_PROFILE:
            if r["split"] != "train" or not take.startswith(("side_roll_", "safety_roll_")):
                continue
        elif profile in EXERCISE_SPLITS:
            if r["split"] != EXERCISE_SPLITS[profile] or not take.startswith(("crawl_idle_to_idle_", "push_up_stop_", "burpee_")):
                continue
        elif "stand_up_lying" not in take:
            continue
        path = Path(r["source"])
        if path.is_absolute() or ".." in path.parts or Path(r["key"]).name != r["key"] or r["key"] in seen:
            raise ValueError(f"Invalid or duplicate recording {r['key']}")
        seen.add(r["key"])
        rows.append(r)
    return rows


def convert_one(task, *, group_for_body=contact_group):
    row, source_root, stage, output, supports = task
    retarget = converter()
    audit = retarget.audit
    path = source_root / row["source"]
    qpos, timing = load_csv(path, retarget.gnames)
    if len(qpos) != timing["frames"] or timing["source_frames"] != row["declared_frames"]:
        raise ValueError(f"Frame count differs from the original catalog for {row['key']}")
    motion, quality = retarget.convert(qpos)
    report = dict(source_sha256=digest(path), split=row["split"], subject=row["actor"],
                  timing=timing, retarget=quality, crossings=0, geometry={})
    panel = []
    if not quality["accepted"]:
        return row["key"], report, panel
    ids = {group: [] for group in supports}
    for i, body in enumerate(audit.model.geom_bodyid):
        group = group_for_body(audit.model.body(body).name)
        if body and audit.model.geom_contype[i] and group in ids:
            ids[group].append(i)
    if not all(ids.values()):
        raise ValueError("Incomplete upper-body collision geometry")
    crossings, windows = supported_windows(motion, audit, ids)
    report["crossings"] = crossings
    for target, (start, end) in windows.items():
        key = f"{target}_{row['key']}_{start}"
        span = {k: v[start:end].copy() for k, v in motion.items() if k != "fps"}
        span["fps"] = 50
        check = audit.check(span)
        report["geometry"][key] = check
        if not check["accepted"]:
            continue
        name = key + ".pkl"
        joblib.dump(span, stage / name)
        panel.append(dict(key=key, original_key=row["key"], family="floor", target_support=target,
                          split=row["split"], subject=row["actor"], source=row["source"],
                          source_sha256=report["source_sha256"], frames=[start, end],
                          path=str(output / name), sha256=digest(stage / name)))
    return row["key"], report, panel


def prepare(inventory, bones, output, workers, supports, profile="lying"):
    if output.exists():
        raise FileExistsError(output)
    rows = select(read(inventory), profile)
    required_split = EXERCISE_SPLITS.get(profile, "train")
    if workers < 1 or not any(r["split"] == required_split for r in rows):
        raise ValueError(f"Expected {required_split} recordings and at least one worker")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "clips"
        stage.mkdir()
        reports, panel = {}, []
        tasks = [(r, bones, stage, output, supports) for r in rows]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, report, windows in pool.map(convert_one, tasks):
                reports[key] = report
                panel.extend(windows)
        write(stage / "geometry.json", reports)
        manifest = dict(motions=panel, inventory_sha256=digest(inventory),
                        recordings=dict(Counter(r["split"] for r in rows)), supports=list(supports))
        if profile != "lying":
            manifest["profile"] = profile
        manifest.update(geometry_sha256=digest(stage / "geometry.json"), independent_test_used=False)
        write(stage / "motions.json", manifest)
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "bones", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--profile", choices=("lying", ROLL_PROFILE, *EXERCISE_SPLITS), default="lying")
    groups = ("elbow", "hip_or_torso", "shoulder", "chest")
    p.add_argument("--supports", nargs="+", choices=groups, default=groups)
    a = p.parse_args()
    prepare(a.inventory, a.bones, a.output, a.workers, a.supports, a.profile)
