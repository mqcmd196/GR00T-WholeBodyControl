"""Add physically achieved floor rises to the on-policy motion library of a demonstration teacher."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from pm01.floor_approach_command import loaded_hold
from pm01.floor_physical_references import REPLAY_SEEDS
from pm01.floor_pose_transfer import DELAYS
from pm01.floor_reset_geometry import ground_clearances
from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write
from pm01.prepare_floor_com_lift import table as com_table
from pm01.prepare_floor_support_points import prepare as support_table


def achieved_rows(parent, capture, audit, dataset, cohort, raw):
    evidence, actions = read(capture), read(audit)
    samples = read(parent / dataset / "manifest.json")
    if (
        evidence["split"] != "train"
        or actions["split"] != "train"
        or not actions["eligible"]
        or any(doc["independent_test_used"] for doc in (evidence, actions, samples))
        or actions["capture"] != digest(capture)
        or samples["audit"] != digest(audit)
        or samples["samples"] != digest(parent / dataset / "samples.pt")
        or {s["key"] for s in samples["sources"]} != set(actions["accepted"])
    ):
        raise ValueError("The achieved references must match the verified training action dataset")
    expected_cases = {(seed, delay) for seed in REPLAY_SEEDS for delay in DELAYS}
    train_recordings = {(r["subject"], r["source"]) for r in raw.values() if r["split"] == "train"}
    for s in samples["sources"]:
        k = s["key"]
        ref, report = evidence["records"][k], actions["reports"][k]
        source = raw[ref["target"]]
        if (
            not report["qualifies"]
            or report["sha256"] != s["demonstration_sha256"]
            or not ref["geometry"]["accepted"]
            or digest(ref["path"]) != ref["sha256"]
            or ref["split"] != source["split"]
            or source["split"] != "train"
            or ref["source"] != source["source"]
            or ref["subject"] != source["subject"]
            or ref["donor_source"] != s["donor_source"]
            or (ref["donor_subject"], ref["donor_source"]) not in train_recordings
            or (s["person"], s["source"]) != (ref["subject"], ref["source"])
            or len(report["cases"]) != len(expected_cases)
            or {(c["seed"], c["delay_ms"]) for c in report["cases"]} != expected_cases
            or not all(loaded_hold(c) for c in report["cases"])
        ):
            raise ValueError(f"Unverified physical reference {k}")
        item = joblib.load(ref["path"])
        frames = len(item["dof"])
        if item["fps"] != 50 or frames != ref["geometry"]["frames"] or item["dof"].shape != (frames, 24):
            raise ValueError(f"Unexpected PM01 trajectory shape {k}")
        yield (
            dict(
                key=k,
                parent_key=ref["target"],
                cohort=cohort,
                source=ref["source"],
                source_frames=source["frames"],
                donor_source=ref["donor_source"],
                subject=ref["subject"],
                family="floor",
                split="train",
                target_support=source["target_support"],
                frames=[0, frames],
                path=ref["path"],
                sha256=ref["sha256"],
            ),
            item,
        )


def prepare(parent, original_capture, original_audit, extra_capture, extra_audit, output):
    if output.exists():
        raise FileExistsError(output)
    prior = read(parent / "decision.json")
    initial = digest(parent / "teacher/initial.pt")
    if initial != prior["source_actor_critic_adam_scheduler"]:
        raise ValueError("The initial checkpoint differs from the matched teacher protocol")
    floor = read(parent / "lying-training-panel.json")["motions"]
    raw = {r["key"]: r for r in floor}
    clips = read(parent / "data/manifest.json")["clips"]
    original = {r["key"]: r for r in clips}
    library = joblib.load(parent / "data/train.pkl")
    resets, contact, daily = [read(parent / n) for n in ("floor_resets.json", "contact.json", "daily.json")]
    if (
        set(original) != set(library)
        or len(original) != len(clips)
        or resets["source_manifest"] != digest(parent / "data/train.pkl")
        or any(r["split"] != "train" for r in clips)
    ):
        raise ValueError("Invalid parent training motion catalog")
    motions, paired = [], set()
    for cohort, capture, audit, dataset in (
        ("original", original_capture, original_audit, "demonstrations"),
        ("additional", extra_capture, extra_audit, "transfer_demonstrations"),
    ):
        for motion, item in achieved_rows(parent, capture, audit, dataset, cohort, raw):
            k, source = motion["key"], motion["parent_key"]
            if (
                k in library
                or source in paired
                or contact["family"][source] != 2
                or resets["phases"][source] != [0]
            ):
                raise ValueError(f"Expected a unique floor rise paired to a stationary frame-zero source {k}")
            paired.add(source)
            motions.append(motion)
            library[k] = item
            original[source]["weight"] /= 2
            clips.append({**original[source], "key": k})
            resets["phases"][k] = [0]
            contact["family"][k] = 2
    if not np.isclose(sum(c["weight"] for c in clips), 1) or not paired:
        raise ValueError("Invalid paired training probabilities")
    daily["new_activities"] = sorted(set(daily["new_activities"]) | {r["key"] for r in motions})

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "trial"
        (stage / "data").mkdir(parents=True)
        (stage / "teacher").mkdir()
        for name in ("assets", "sources", "demonstrations", "transfer_demonstrations"):
            (stage / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        for name in ("trunk-geometry.json", "exercise-panel.json", "demo-loss.json", "teacher/train.yaml"):
            shutil.copyfile(parent / name, stage / name)
        for name in ("initial.pt", "last.pt"):
            shutil.copyfile(parent / "teacher/initial.pt", stage / "teacher" / name)
        joblib.dump(library, stage / "data/train.pkl")
        resets["source_manifest"] = digest(stage / "data/train.pkl")
        for name, payload in (
            ("data/manifest.json", dict(clips=clips)),
            ("daily.json", daily),
            ("contact.json", contact),
            ("floor_resets.json", resets),
            ("achieved-panel.json", dict(motions=motions)),
            ("lying-training-panel.json", dict(motions=floor + motions)),
        ):
            write(stage / name, payload)
        panel = stage / "lying-training-panel.json"
        support_table(panel, stage / "floor-support.npz", assets=stage / "assets")
        com_table(panel, stage / "floor-com.npz", stage / "assets")
        targets = read(parent / "stationary-clearances.json")["targets"]
        extra = ground_clearances(
            MotionAudit(stage / "assets"), stage / "achieved-panel.json", stage / "floor_resets.json"
        )
        if any(0 not in ticks for ticks in extra.values()):
            raise ValueError(
                f"Unqualified stationary start(s): {[k for k, ticks in extra.items() if 0 not in ticks]}"
            )
        targets.update({key: {"0": ticks[0][1]} for key, ticks in extra.items()})
        write(
            stage / "stationary-clearances.json",
            dict(panel=digest(panel), resets=digest(stage / "floor_resets.json"), targets=targets),
        )
        write(
            stage / "decision.json",
            dict(
                source_actor_critic_adam_scheduler=initial,
                parent_teacher=prior["parent_teacher"],
                updates=prior["updates"],
                parent_protocol=digest(parent / "decision.json"),
                parent_library=digest(parent / "data/train.pkl"),
                paired_library=resets["source_manifest"],
                paired_motions=len(motions),
                paired_probability=sum(r["weight"] for r in clips if r["key"] in paired),
                independent_test_used=False,
            ),
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "original-capture", "original-audit", "extra-capture", "extra-audit", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    prepare(**vars(parser.parse_args()))
