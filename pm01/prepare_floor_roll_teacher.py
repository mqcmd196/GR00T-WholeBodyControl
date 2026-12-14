"""Extend a matched SDK-trunk teacher with measured, training-only roll-to-stand references."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import joblib
from omegaconf import OmegaConf

from pm01.floor_reset_geometry import ground_clearances
from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write
from pm01.prepare_floor_com_lift import table as com_table
from pm01.prepare_floor_support_points import prepare as support_points


def prepare(parent, qualification, loads, output):
    if output.exists():
        raise FileExistsError(output)
    spec = read(qualification)
    old = read(parent / "decision.json")
    initial = parent / "teacher/initial.pt"
    config = OmegaConf.load(parent / "teacher/train.yaml")
    if (
        not spec["ready"]
        or spec["independent_test_used"]
        or spec["sdk"] != digest(loads)
        or spec["initial"] != digest(initial)
        or old["source_actor_critic_adam_scheduler"] != spec["initial"]
        or config.callbacks.checkpoint._target_ != "pm01.retained_ppo.FloorTrunkGeometryCallback"
    ):
        raise ValueError("Expected the measured roll panel and matching SDK-trunk teacher")
    rolls = spec["motions"]
    people = Counter(r["subject"] for r in rolls)
    if len(people) < 2 or len({r["source"] for r in rolls}) != len(rolls):
        raise ValueError("Expected multiple training people and distinct original recordings")
    rows = read(parent / "data/manifest.json")["clips"]
    library = joblib.load(parent / "data/train.pkl")
    prior_floor = read(parent / "lying-training-panel.json")["motions"]
    exercises = {r["key"] for r in read(parent / "exercise-panel.json")["motions"]}
    source = {r["source"] for r in rows}
    resets = read(parent / "floor_resets.json")
    if (
        library.keys() != {r["key"] for r in rows}
        or any(r["split"] != "train" for r in rows)
        or resets["source_manifest"] != digest(parent / "data/train.pkl")
    ):
        raise ValueError("Unexpected parent training catalog or stationary reset table")
    contact, daily = [read(parent / n) for n in ("contact.json", "daily.json")]
    mass = sum(r["weight"] for r in rows if r["key"] in exercises)
    if abs(mass - 0.125) > 1e-7:
        raise ValueError("Expected one eighth of training draws assigned to floor exercises")
    for r in rows:
        if r["key"] in exercises:
            r["weight"] /= 2
    for r in rolls:
        k = r["key"]
        if (
            k in library
            or r["source"] in source
            or r["split"] != "train"
            or digest(r["path"]) != r["sha256"]
            or not spec["checks"][k]["training_geometry"]["accepted"]
            or spec["checks"][k]["rotation_deg"] < 30
            or 2 * r["paired_loaded"] < r["paired_conditions"]
        ):
            raise ValueError(f"Invalid measured training roll {k}")
        library[k] = joblib.load(r["path"])
        rows.append(
            dict(
                key=k,
                group=r["target_support"],
                subject=r["subject"],
                source=r["source"],
                split="train",
                weight=mass / (2 * len(people) * people[r["subject"]]),
            )
        )
        resets["phases"][k] = [0]
        contact["family"][k] = 2
    daily["new_activities"] = sorted(set(daily["new_activities"]) | {r["key"] for r in rolls})
    if abs(sum(r["weight"] for r in rows) - 1) > 1e-7:
        raise ValueError("Training draw probabilities must sum to one")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "trial"
        (stage / "data").mkdir(parents=True)
        (stage / "teacher").mkdir()
        for n in ("assets", "sources"):
            (stage / n).symlink_to((parent / n).resolve(strict=True), target_is_directory=True)
        for n in ("exercise-panel.json", "trunk-geometry.json", "teacher/train.yaml"):
            shutil.copyfile(parent / n, stage / n)
        for n in ("initial.pt", "last.pt"):
            shutil.copyfile(initial, stage / "teacher" / n)
        joblib.dump(library, stage / "data/train.pkl")
        resets["source_manifest"] = digest(stage / "data/train.pkl")
        for name, contents in (
            ("data/manifest.json", dict(clips=rows)),
            ("floor_resets.json", resets),
            ("daily.json", daily),
            ("contact.json", contact),
            ("roll-panel.json", dict(motions=rolls)),
            ("lying-training-panel.json", dict(motions=prior_floor + rolls)),
        ):
            write(stage / name, contents)
        panel = stage / "lying-training-panel.json"
        support_points(panel, stage / "floor-support.npz", assets=stage / "assets")
        com_table(panel, stage / "floor-com.npz", stage / "assets")
        # The baseline measured its original clearances before the switch to SDK trunk surfaces.
        # Retain those targets exactly and measure only the new roll poses on the current surfaces.
        targets = read(parent / "stationary-clearances.json")["targets"]
        extra = ground_clearances(
            MotionAudit(stage / "assets"), stage / "roll-panel.json", stage / "floor_resets.json"
        )
        if any(0 not in poses for poses in extra.values()):
            raise ValueError("A selected roll lacks a valid starting clearance")
        targets.update({k: {"0": p[0][1]} for k, p in extra.items()})
        write(
            stage / "stationary-clearances.json",
            dict(panel=digest(panel), resets=digest(stage / "floor_resets.json"), targets=targets),
        )
        write(
            stage / "decision.json",
            dict(
                source_actor_critic_adam_scheduler=spec["initial"],
                parent_teacher=old["parent_teacher"],
                updates=old["updates"],
                roll_probability=mass / 2,
                roll_qualification=digest(qualification),
                training_people=dict(people),
            ),
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "qualification", "loads", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    prepare(**vars(parser.parse_args()))
