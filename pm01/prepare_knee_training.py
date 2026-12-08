"""Extend a stationary floor teacher's training split with measured knee-to-standing recordings."""

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path
import shutil
import tempfile

import joblib

from pm01.paths import CONFIG, digest, read, write


def supported_keys(report, manifest_hash, direct_teacher):
    if (
        report["plan"] != manifest_hash
        or report["direct_teacher"] != direct_teacher
        or not report["stationary_initial_velocity"]
    ):
        raise ValueError("Support observations must use the same stationary training panel")
    groups = defaultdict(dict)
    for row in report["cases"]:
        case = row["seed"], row["damping"], row["delay_ms"]
        group = groups[row["clip"]]
        if row["split"] != "train" or case in group:
            raise ValueError("Duplicate or non-training support observation")
        loads = row["early_peak_nonfoot_load_n"]
        dominant = max(loads, key=loads.get, default="")
        group[case] = (
            row["floor_start"]
            and row["early_peak_nonfoot_weight_fraction"] >= 0.1
            and dominant in ("LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R")
        )
    passed = {}
    for key, cases in groups.items():
        seeds = {case[0] for case in cases}
        expected = {(s, d, t) for s in seeds for d in ("sdk", "nominal") for t in (0, 20, 40)}
        if len(seeds) < 2 or set(cases) != expected:
            raise ValueError(f"Incomplete reset conditions for {key}")
        if all(cases.values()):
            passed[key] = expected
    return passed


def prepare(parent, studies, output):
    panel = studies / "references/motions.json"
    plan_hash = digest(panel)
    ordinary, teacher = [
        supported_keys(read(studies / name), plan_hash, direct)
        for name, direct in (("window-sonic.json", False), ("window-teacher.json", True))
    ]
    with (CONFIG / "motions.tsv").open() as stream:
        catalog = list(csv.DictReader(stream, delimiter="\t"))
    training = {r["key"]: r for r in catalog if r["split"] == "train"}
    held_people = {r["subject"] for r in catalog if r["split"] != "train" and r["source"].endswith(".csv")}
    held_sources = {r[col] for r in catalog if r["split"] != "train" for col in ("source", "sha256")}
    rows = read(parent / "data/manifest.json")["clips"]
    lib = joblib.load(parent / "data/train.pkl")
    resets = read(parent / "floor_resets.json")
    if resets["source_manifest"] != digest(parent / "data/train.pkl") or set(lib) != {r["key"] for r in rows}:
        raise ValueError("Stationary reset inputs do not match the original teacher library")
    prior_sources = {r["source"] for r in rows}
    selected = []
    for r in read(panel)["motions"]:
        k = r["key"]
        if r["group"] != "bones" or k not in ordinary or k not in teacher:
            continue
        source = training[r["origin_key"]]
        if ordinary[k] != teacher[k] or r["split"] != "train" or r["family"] != "floor":
            raise ValueError(f"Inconsistent training windows for {k}")
        if (r["source"], r["source_sha256"], r["subject"]) != (
            source["source"],
            source["sha256"],
            source["subject"],
        ):
            raise ValueError(f"Training catalog mismatch for {k}")
        if r["source"] in held_sources or r["source_sha256"] in held_sources or r["subject"] in held_people:
            raise ValueError(f"Held-out training source for {k}")
        if r["source"] in prior_sources:
            continue
        if k in lib or digest(r["path"]) != r["sha256"]:
            raise ValueError(f"Duplicate or changed motion {k}")
        item = joblib.load(r["path"])
        if item["fps"] != 50 or len(item["dof"]) != r["frames"][1] - r["frames"][0]:
            raise ValueError(f"Unexpected timing in {k}")
        lib[k] = item
        selected.append(r)
    counts = Counter(r["subject"] for r in selected)
    if len(counts) < 8 or len(selected) < 12 or len({r["source"] for r in selected}) != len(selected):
        raise ValueError("Expected at least twelve distinct knee recordings from eight training people")
    for row in rows:
        if row["group"] == "recording":
            row["weight"] *= 0.40 / 0.65
    for r in selected:
        rows.append(
            dict(
                key=r["key"],
                group="supported_knee",
                split="train",
                source=r["source"],
                subject=r["subject"],
                weight=0.25 / (len(counts) * counts[r["subject"]]),
            )
        )
        resets["phases"][r["key"]] = [0]
    if not math.isclose(sum(row["weight"] for row in rows), 1.0, abs_tol=1e-8):
        raise ValueError("Unexpected original sampling mass")
    target = output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "stage"
        (out / "data").mkdir(parents=True)
        (out / "teacher").mkdir()
        for name in ("assets", "sources"):
            (out / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        for name in ("train.yaml", "initial.pt"):
            shutil.copyfile(parent / "teacher" / name, out / "teacher" / name)
        shutil.copyfile(out / "teacher/initial.pt", out / "teacher/last.pt")
        joblib.dump(lib, out / "data/train.pkl")
        resets["source_manifest"] = digest(out / "data/train.pkl")
        write(out / "data/manifest.json", dict(clips=rows))
        write(out / "floor_resets.json", resets)
        contact, daily = read(parent / "contact.json"), read(parent / "daily.json")
        contact["family"].update({r["key"]: 2 for r in selected})
        daily["new_activities"] = sorted(set(daily["new_activities"]) | {r["key"] for r in selected})
        write(out / "contact.json", contact)
        write(out / "daily.json", daily)
        shutil.copyfile(parent / "training-panel.json", out / "training-panel.json")
        write(out / "knee-training-panel.json", dict(motions=selected))
        write(
            out / "inputs.json",
            dict(
                train_sha256=resets["source_manifest"],
                parent_library=digest(parent / "data/train.pkl"),
                parent_initial=digest(parent / "teacher/initial.pt"),
                panel=plan_hash,
                people=dict(counts),
                motion_count=len(lib),
                extra_keys=[r["key"] for r in selected],
            ),
        )
        out.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "studies", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.parent, args.studies, args.output)
