"""Prepare subject-separated, outcome-blind floor starts from unused validation people."""

import argparse
from collections import Counter
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from pm01.lying_recovery_references import convert_one
from pm01.paths import digest, read, write

TAKES = (
    "jump_from_box_to_safety_roll_",
    "side_roll_",
    "safety_roll_",
    "jump_to_shoulder_roll_",
    "tiger_jump_to_shoulder_roll_",
    "cartwheel_r_",
    "kneeling_stop_",
)
REGIONS = ("elbow", "hip_or_torso", "shoulder", "chest")


def candidates(inventory, training, donors, previous):
    excluded = {r["subject"] for r in previous["results"].values()}
    excluded.update(s for d in donors.values() for s in d["people"])
    excluded.update(r["subject"] for r in training if r.get("subject"))
    sources = {r["source"] for r in training} | {s for d in donors.values() for s in d["sources"]}
    for source in sources:
        match = re.search(r"__(A[0-9]+)\.csv$", source)
        if match:
            excluded.add(match[1])
    splits = {}
    selected = []
    for r in inventory:
        if splits.setdefault(r["actor"], r["split"]) != r["split"]:
            raise ValueError("Source catalog mixes splits for one person")
        if r["split"] != "validation" or r["actor"] in excluded or r["source"] in sources:
            continue
        if r["mirrored"] or not r["locally_available"] or not r["take"].lower().startswith(TAKES):
            continue
        p = Path(r["source"])
        if p.is_absolute() or ".." in p.parts or p.stem != r["key"] or not p.stem.endswith("__" + r["actor"]):
            raise ValueError("Invalid source path or actor identity")
        selected.append(r)
    if len({r["source"] for r in selected}) != len(selected) or len({r["key"] for r in selected}) != len(selected):
        raise ValueError("Duplicate source")
    return sorted(selected, key=lambda r: r["key"])


def geometry(catalog, bones, work, rehearsal, previous, output):
    plan = read(rehearsal / "plan.json")
    audit = read(rehearsal / "verified.json")
    if not audit["gates"]["0"]["eligible"] or plan["split"] != "train" or plan["independent_test_used"]:
        raise ValueError("Zero-delay training did not qualify")
    prior = read(previous / "partial.json")
    if digest(previous / "partial.json") != read(previous / "verified.json")["files"]["partial.json"]:
        raise ValueError("Previous validation identity list changed")
    train = read(work / "data/manifest.json")["clips"] + read(work / "lying-training-panel.json")["motions"]
    selected = candidates(read(catalog), train, plan["donors"], prior)
    if not selected:
        raise ValueError("No unused development recordings")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "clips"
        stage.mkdir()
        reports, motions = {}, []
        for i, row in enumerate(selected, 1):
            key, report, windows = convert_one((row, bones, stage, output, REGIONS))
            reports[key] = dict(report, source=row["source"], take=row["take"])
            motions.extend(windows)
            print(f"{i}/{len(selected)} {key}: {len(windows)} windows", flush=True)
        write(stage / "geometry.json", reports)
        write(
            stage / "motions.json",
            dict(
                motions=motions,
                sources={r["key"]: r["source"] for r in selected},
                people=dict(Counter(r["actor"] for r in selected)),
                catalog=digest(catalog),
                geometry=digest(stage / "geometry.json"),
                training=digest(rehearsal / "verified.json"),
                previous=digest(previous / "partial.json"),
                split="validation",
                independent_test_used=False,
            ),
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "bones", "work", "rehearsal", "previous", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    geometry(**vars(parser.parse_args()))
