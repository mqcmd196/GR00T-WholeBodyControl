"""Compare the intended BVH pelvis orientation with the PM01 reference on every walking clip."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def compare_clip(item, record, raw, offset):
    # Same Y-up to Z-up transform and right-multiplied pelvis offset as the LAFAN GMR driver.
    axes = Rotation.from_matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    start = int(record["start_frame"])
    raw_frames = start + np.arange(len(item["root_rot"])) * (30 / item["fps"])
    lo, hi = int(np.floor(raw_frames[0])), int(np.ceil(raw_frames[-1]))
    if lo < 0 or hi >= len(raw.quats) or raw.bones[0] != "Hips":
        raise ValueError(f"Invalid source interval for {record['key']}")
    rotations = Rotation.from_quat(raw.quats[lo : hi + 1, 0], scalar_first=True)
    target = axes * Slerp(np.arange(lo, hi + 1), rotations)(raw_frames) * offset
    actual = Rotation.from_quat(item["root_rot"], scalar_first=True)
    errors = np.rad2deg((target.inv() * actual).magnitude())

    def tilt(rotations):
        return np.rad2deg(np.arccos(rotations.as_matrix()[:, 2, 2].clip(-1, 1)))

    first = slice(0, 2 * item["fps"])
    return dict(
        clip=record["key"],
        split=record["split"],
        source=record["source"],
        start_frame=start,
        source_sha256=record["sha256"],
        frames=len(errors),
        fps=item["fps"],
        intended_tilt_first_2s_deg=float(np.median(tilt(target)[first])),
        robot_tilt_first_2s_deg=float(np.median(tilt(actual)[first])),
        pelvis_error_first_2s_deg=float(np.median(errors[first])),
        pelvis_error_median_deg=float(np.median(errors)),
        pelvis_error_p95_deg=float(np.percentile(errors, 95)),
        pelvis_error_over_45_fraction=float(np.mean(errors > 45)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    import wandb

    from pm01.paths import CONFIG, DATA, GMR, digest, read, write

    sys.path.insert(0, str(GMR))
    from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh

    prepared = read(args.work / "prepared.json")
    manifest = DATA / "manifest.json"
    if digest(manifest) != prepared["data/manifest.json"]:
        raise ValueError("Prepared manifest changed")
    settings = CONFIG / "lafan_edu.json"
    joint, _, _, _, quat = read(settings)["ik_match_table1"]["LINK_BASE"]
    if joint != "Hips":
        raise ValueError("Unexpected pelvis mapping")
    offset = Rotation.from_quat(quat, scalar_first=True)
    sources = defaultdict(list)
    for rec in read(manifest)["clips"]:
        if (
            rec["split"] in ("train", "validation")
            and rec["key"].startswith("walk")
            and rec["source"].endswith(".bvh")
        ):
            sources[rec["source"]].append(rec)
    rows = []
    for name, records in sorted(sources.items()):
        path = DATA / "raw" / name
        if {r["sha256"] for r in records} != {digest(path)}:
            raise ValueError(f"Raw BVH changed: {name}")
        raw = read_bvh(str(path))
        for rec in records:
            clip = DATA / "clips" / (rec["key"] + ".pkl")
            receipt = read(clip.with_suffix(".json"))
            if (
                digest(clip) != receipt["sha256"]
                or receipt["provenance"]["record"]["sha256"] != rec["sha256"]
                or receipt["provenance"]["conversion"]["lafan_edu.json"] != digest(settings)
            ):
                raise ValueError(f"Prepared clip changed: {clip}")
            rows.append(compare_clip(joblib.load(clip), rec, raw, offset))
    if not rows:
        raise ValueError("The manifest contains no recorded LAFAN walking motions")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group=os.getenv("PM01_GROUP"),
        name="LAFAN pelvis pose after IK",
        mode="disabled" if args.no_wandb else "online",
        dir=str(args.out.parent),
    ) as run:
        write(
            args.out,
            dict(
                manifest_sha256=digest(manifest),
                mapping_sha256=digest(settings),
                independent_test_used=False,
                clips=rows,
                wandb=run.url,
            ),
        )
        run.summary["walking_clips"] = len(rows)
        if not args.no_wandb:
            run.save(str(args.out.resolve()), base_path=str(args.out.parent.resolve()), policy="now")


if __name__ == "__main__":
    main()
