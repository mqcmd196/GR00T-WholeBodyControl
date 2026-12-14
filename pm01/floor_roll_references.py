"""Measure low pelvis rotation and usable stationary contacts in BONES training rolls."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation

from pm01.lying_recovery_references import ROLL_PROFILE, select
from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write
from pm01.prepare_floor_exercises import choose_recordings


def low_rotation(motion):
    """Largest gravity-vector turn in a continuous low interval of at most half a second."""
    low = motion["root_trans_offset"][:, 2] < 0.45
    if motion["fps"] != 50 or len(low) != len(motion["root_rot"]):
        raise ValueError("Expected 50 Hz floating-base poses")
    gravity = Rotation.from_quat(motion["root_rot"], scalar_first=True).inv().apply([0.0, 0.0, -1.0])
    high_count = np.r_[0, np.cumsum(~low)]
    closest = 1.0
    for lag in range(1, min(26, len(low))):
        inside = high_count[lag + 1 :] == high_count[: -(lag + 1)]
        if inside.any():
            dots = (gravity[lag:] * gravity[:-lag]).sum(axis=1)
            closest = min(closest, float(dots[inside].min()))
    return float(np.rad2deg(np.arccos(np.clip(closest, -1, 1))))


def measure(parent, inventory, panel, loads, sonic, output):
    spec, report = read(panel), read(loads)
    catalog = {r["key"]: r for r in select(read(inventory), ROLL_PROFILE)}
    if (
        spec.get("profile") != ROLL_PROFILE
        or spec["inventory_sha256"] != digest(inventory)
        or spec["geometry_sha256"] != digest(panel.parent / "geometry.json")
        or report["plan"] != digest(panel)
        or report["teacher"] != digest(parent / "teacher/initial.pt")
        or report["sonic"] != digest(sonic)
        or report["split"] != "train"
        or report["start_frames"] != [0]
        or report["hold_ticks"] != 100
    ):
        raise ValueError("The training-only roll panel and paired stationary SDK trials must agree")
    geom = read(panel.parent / "geometry.json")
    if set(catalog) != set(geom):
        raise ValueError("Missing original recordings")
    audit = MotionAudit(parent / "assets")
    old_sources = {r["source"] for r in read(parent / "data/manifest.json")["clips"]}
    checks, qualified = {}, []
    for row in spec["motions"]:
        k = row["key"]
        raw = catalog[row["original_key"]]
        original = geom[row["original_key"]]
        if (
            k in checks
            or row["split"] != raw["split"]
            or row["subject"] != raw["actor"]
            or row["source"] != raw["source"]
            or row["source_sha256"] != original["source_sha256"]
            or not original["geometry"][k]["accepted"]
            or digest(row["path"]) != row["sha256"]
        ):
            raise ValueError(f"Invalid provenance for {k}")
        motion = joblib.load(row["path"])
        if len(motion["dof"]) != row["frames"][1] - row["frames"][0]:
            raise ValueError(f"Unexpected clip length for {k}")
        angle = low_rotation(motion)
        quality = audit.check(motion)
        checks[k] = dict(
            rotation_deg=angle, training_geometry=quality, in_parent=row["source"] in old_sources
        )
        if angle >= 30 and quality["accepted"] and row["source"] not in old_sources:
            qualified.append(row)
    seeds = sorted({c["seed"] for c in report["cases"]})
    # Check coverage of every original trial before applying the kinematic filter.
    choose_recordings(spec["motions"], report["cases"], seeds)
    keys = {r["key"] for r in qualified}
    cases = [c for c in report["cases"] if c["clip"] in keys]
    chosen = choose_recordings(qualified, cases, seeds) if qualified else []
    people = sorted({r["subject"] for r in chosen})
    result = dict(
        motions=chosen,
        subjects=people,
        ready=len(people) >= 2,
        checks=checks,
        seeds=seeds,
        sources=len(catalog),
        panel=digest(panel),
        inventory=digest(inventory),
        sdk=digest(loads),
        initial=report["teacher"],
        common_sonic=report["sonic"],
        independent_test_used=False,
    )
    write(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("parent", "inventory", "panel", "loads", "sonic", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    measure(**vars(parser.parse_args()))
