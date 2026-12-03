"""Prepare paired training recordings of picking up and putting down objects for short-preview tracking."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path

from pm01.daily_finetune import convert
from pm01.paths import CONFIG, PACKAGE, digest, read, write


def prepare(a):
    rows = read(a.inventory)
    pairs = read(a.pairs_manifest)
    excluded = set(pairs["held_subjects"]) | {r["actor"] for r in rows if r["split"] != "train"}
    for plan in a.reserve:
        for values in read(plan).values():
            if isinstance(values, list):
                excluded.update(v["subject"] for v in values if isinstance(v, dict) and "subject" in v)
    with (CONFIG / "motions.tsv").open() as f:
        catalog = list(csv.DictReader(f, delimiter="\t"))
    excluded.update(r["subject"] for r in catalog if r["split"] != "train")
    forbidden_hash = {r["sha256"] for r in catalog}
    used = {r["key"] for r in catalog}
    paths = {}
    for entry in rows:
        key = entry["key"]
        tag = next((s for s in ("pick_up", "put_down") if s in key.lower()), None)
        if (
            tag
            and entry["split"] == "train"
            and entry["actor"] not in excluded
            and entry["locally_available"]
            and not entry["mirrored"]
            and key not in used
        ):
            paths.setdefault(tag, defaultdict(list))[entry["actor"]].append(entry)
    selected = []

    def order(k):
        return hashlib.sha256(("paired-daily-actions-v1/" + k).encode()).digest()

    for family in ("pick_up", "put_down"):
        by_person = paths[family]
        for values in by_person.values():
            values.sort(key=lambda r: order(r["key"]))
        group = []
        for i in range(max(map(len, by_person.values()))):
            for person in sorted(by_person, key=order):
                if i >= len(by_person[person]):
                    continue
                r = by_person[person][i]
                sha = digest(a.bones / r["source"])
                if sha in forbidden_hash:
                    continue
                forbidden_hash.add(sha)
                group.append(
                    dict(
                        key=r["key"], subject=person, split="train", source=r["source"], sha256=sha, family=family
                    )
                )
                if len(group) == a.per_family:
                    break
            if len(group) == a.per_family:
                break
        if len(group) != a.per_family:
            raise ValueError(f"Insufficient distinct eligible training sources for {family}")
        selected += group
    a.output.mkdir(parents=True, exist_ok=True)
    cache = a.output / "converted"
    cache.mkdir(exist_ok=True)
    spec = dict(
        fps=50,
        frames=500,
        source={
            k: digest(PACKAGE / k)
            for k in (
                "motions.py",
                "daily_finetune.py",
                "bones_retarget.py",
                "retarget_limits.py",
                "multimotion_audit.py",
            )
        },
    )
    plan = dict(
        input_registry=digest(a.inventory),
        pairs_manifest=digest(a.pairs_manifest),
        reserve_manifests=[digest(p) for p in a.reserve],
        selected=selected,
        excluded_people=sorted(excluded),
        conversion=spec,
    )
    name = a.output / "selection.json"
    if name.exists() and read(name) != plan:
        raise ValueError("Use a fresh directory for different inputs")
    write(name, plan)
    with ProcessPoolExecutor(a.workers) as pool:
        receipts = list(pool.map(convert, [(row, a.bones, cache, spec) for row in selected]))
    accepted = [r for r in receipts if r["quality"]["accepted"]]
    if not accepted:
        raise ValueError("No object-handling recording passed the existing geometry criteria")
    write(
        a.output / "accepted.json",
        dict(
            plan_sha256=digest(name),
            records=[dict(r["input"], frames=r["frames"], output_sha256=r["output_sha256"]) for r in accepted],
            rejected={
                r["input"]["key"]: r["quality"]["rejection_reasons"]
                for r in receipts
                if not r["quality"]["accepted"]
            },
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("inventory", "pairs-manifest", "bones", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--reserve", type=Path, action="append", default=[])
    parser.add_argument("--per-family", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    if min(a.per_family, a.workers) < 1:
        parser.error("Positive worker and recording counts required")
    prepare(a)
