"""Compare source-aligned IK seeds on training walks using the same motion and frozen teacher."""

import argparse
import os
from pathlib import Path
import sys

import joblib
from scipy.spatial.transform import Rotation


def retarget(key, record, folder, mapping, intervention):
    from pm01.motions import lafan_clip
    from pm01.multimotion_audit import MotionAudit
    from pm01.paths import DATA, GMR, digest
    from pm01.walk_source_pose import compare_clip

    sys.path.insert(0, str(GMR))
    from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh

    raw = DATA / "raw" / record["source"]
    if digest(raw) != record["sha256"]:
        raise ValueError(f"Raw walking recording changed: {raw}")
    candidate = lafan_clip(
        record, align_walk_start=intervention == "seed", prioritize_pelvis=intervention == "pelvis"
    )
    geometry = MotionAudit().check(candidate)
    pose = compare_clip(candidate, record, read_bvh(str(raw)), mapping)
    out = folder / (key + ".pkl")
    tmp = out.with_suffix(".tmp")
    joblib.dump(candidate, tmp)
    tmp.replace(out)
    return dict(clip=key, geometry=geometry, source_pose=pose, candidate_sha256=digest(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "out", "source-audit", "checkpoint", "training-sdk"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--intervention",
        choices=("seed", "pelvis"),
        default="seed",
        help="Align the initial XY/yaw or prioritize pelvis orientation in the final IK solve",
    )
    p.add_argument("--all", action="store_true", help="Measure every original LAFAN training walk")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-wandb", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    args.out = args.out.resolve()
    args.work = args.work.resolve()
    if args.out.is_relative_to(args.work / "data"):
        p.error("Choose a separate output directory outside the original data")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["PM01_WORK"] = str(args.work)
    import fcntl

    import wandb

    from pm01.paths import CONFIG, DATA, digest, read, write
    from pm01.teacher_validation import case_key, score_policy

    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = read(args.work / "prepared.json")
        original = read(args.training_sdk)
        audited = read(args.source_audit)
        checkpoint_sha = digest(args.checkpoint)
        mapping = CONFIG / "lafan_edu.json"
        if (
            digest(DATA / "manifest.json") != audited["manifest_sha256"]
            or audited["manifest_sha256"] != inputs["data/manifest.json"]
            or audited["mapping_sha256"] != digest(mapping)
            or original["manifest_sha256"] != audited["manifest_sha256"]
            or original["train_sha256"] != inputs["data/train.pkl"]
            or original["checkpoint_sha256"] != checkpoint_sha
        ):
            raise ValueError("Source audit, training SDK panel, dataset or teacher differ")
        records = {r["key"]: r for r in read(DATA / "manifest.json")["clips"] if r["split"] == "train"}
        before = {r["clip"]: r for r in audited["clips"] if r["split"] == "train"}
        if args.all:
            keys = sorted(before)
        else:
            ordered = sorted(
                (r for r in before.values() if r["fps"] == 50),
                key=lambda r: (r["pelvis_error_median_deg"], r["clip"]),
            )
            if len(ordered) < 8:
                p.error("The pilot requires eight 50 Hz training walks; use --all for a smaller corpus")
            keys = [r["clip"] for r in ordered[-4:] + ordered[:4]]
        if not keys or any(
            records[k]["source"] != before[k]["source"] or records[k]["sha256"] != before[k]["source_sha256"]
            for k in keys
        ):
            raise ValueError("Walking sources disagree")
        request = dict(
            source_sha256=digest(args.source_audit),
            train_sdk_sha256=digest(args.training_sdk),
            checkpoint_sha256=checkpoint_sha,
            clips=keys,
            intervention=args.intervention,
            retarget_sha256=digest(Path(__file__).with_name("motions.py")),
            trial_sha256=digest(Path(__file__)),
        )
        receipt = args.out / "inputs.json"
        if receipt.exists() and read(receipt) != request:
            raise ValueError("Output directory belongs to a different experiment")
        write(receipt, request)
        offset = Rotation.from_quat(read(mapping)["ik_match_table1"]["LINK_BASE"][4], scalar_first=True)
        workers = min(args.workers, len(keys))
        converted = joblib.Parallel(n_jobs=workers)(
            joblib.delayed(retarget)(k, records[k], args.out, offset, args.intervention) for k in keys
        )
        accepted = [r["clip"] for r in converted if r["geometry"]["accepted"]]
        workers = min(args.workers, len(accepted))
        new = []
        if workers:
            parts = joblib.Parallel(n_jobs=workers)(
                joblib.delayed(score_policy)(
                    args.checkpoint, {k: joblib.load(args.out / (k + ".pkl")) for k in accepted[i::workers]}
                )
                for i in range(workers)
            )
            new = [r for chunk in parts for r in chunk]
        old = [r for r in original["cases"] if r["clip"] in keys]
        if (
            len(old) != 12 * len(keys)
            or len(new) != 12 * len(accepted)
            or {case_key(r) for r in new} != {case_key(r) for r in old if r["clip"] in accepted}
            or digest(args.checkpoint) != checkpoint_sha
        ):
            raise ValueError("Incomplete paired SDK panel or checkpoint changed")
        with wandb.init(
            project="GEAR_SONIC_PM01_EDU",
            group=os.getenv("PM01_GROUP"),
            name="Source-aligned walking IK",
            mode="disabled" if args.no_wandb else "online",
            dir=str(args.out),
        ) as run:
            output = args.out / "sdk.json"
            write(
                output,
                dict(
                    inputs=request,
                    candidates=converted,
                    original_pose={k: before[k] for k in keys},
                    original_cases=old,
                    candidate_cases=new,
                    independent_test_used=False,
                    wandb=run.url,
                ),
            )
            run.summary.update(
                dict(
                    attempted=len(keys),
                    geometry_passed=len(accepted),
                    original_completions=sum(r["completed"] for r in old if r["clip"] in accepted),
                    candidate_completions=sum(r["completed"] for r in new),
                )
            )
            if not args.no_wandb:
                run.save(str(output), base_path=str(args.out), policy="now")


if __name__ == "__main__":
    main()
