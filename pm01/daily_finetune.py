"""Refine a PM01 SONIC checkpoint on additional subject-disjoint BONES training recordings."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import uuid


def convert(inputs):
    import joblib
    from mink.exceptions import NoSolutionFound

    from pm01.motions import bones_converter, load_csv
    from pm01.paths import digest, read, write

    record, bones, cache, conversion = inputs
    path = bones / record["source"]
    key = record["key"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"Source hash mismatch for {key}")
    motion = cache / (key + ".pkl")
    receipt = motion.with_suffix(".json")
    if receipt.exists():
        old = read(receipt)
        if (
            old["input"] == record
            and old.get("conversion") == conversion
            and (not old["quality"]["accepted"] or motion.exists() and digest(motion) == old["output_sha256"])
        ):
            return old
    converter = bones_converter()
    positions, meta = load_csv(path, converter.gnames)
    positions = positions[:500]
    try:
        item, quality = converter.convert(positions)
    except NoSolutionFound:
        quality = dict(accepted=False, rejection_reasons=["ik_no_solution"])
    accepted = quality["accepted"]
    if accepted:
        temporary = motion.with_suffix(".tmp")
        joblib.dump(item, temporary)
        temporary.replace(motion)
    result = dict(
        input=record,
        conversion=conversion,
        quality=quality,
        frames=len(positions),
        source_frames=meta["source_frames"],
        output_sha256=digest(motion) if accepted else None,
    )
    write(receipt, result)
    return result


def prepare(args):
    import joblib
    from omegaconf import OmegaConf
    import torch

    from pm01.evaluate import SDKWalk, settings
    from pm01.models import build
    from pm01.paths import CONFIG, PACKAGE, WORK, digest, read, write

    work, original = WORK, args.source_work
    if work == original:
        raise ValueError("Choose a separate output directory")
    inputs = read(original / "prepared.json")
    for key, expected in inputs.items():
        if digest(original / key) != expected:
            raise ValueError(f"Changed original recipe input: {key}")
    manifest = read(original / "data/manifest.json")
    old = manifest["clips"]
    with args.index.open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    names = {r["key"] for r in records}
    held_people = {r["subject"] for r in old if r["split"] != "train"}
    used_sources = {r["sha256"] for r in old}
    if (
        not records
        or len(names) != len(records)
        or names & {r["key"] for r in old}
        or len({r["sha256"] for r in records}) != len(records)
        or any(
            r["split"] != "train" or r["subject"] in held_people or r["sha256"] in used_sources for r in records
        )
    ):
        raise ValueError("Additional recordings overlap a held-out subject/source or an existing name")
    conversion = {
        str(f.name): digest(f)
        for f in (
            PACKAGE / "bones_retarget.py",
            PACKAGE / "multimotion_audit.py",
            PACKAGE / "retarget_limits.py",
            original / "assets/pm01_edu.xml",
            original / "assets/pm01_edu.urdf",
            PACKAGE.parent / "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml",
        )
    }
    spec = dict(
        conversion=conversion,
        parent_sha256=digest(args.checkpoint),
        original_inputs=inputs,
        index_sha256=digest(args.index),
        mass=args.mass,
        retention_weight=args.retention,
        updates=args.updates,
        envs=args.envs,
        interval=args.interval,
        actor_lr=args.lr,
        source_work=str(original),
        base_config_sha256=digest(CONFIG / "training.yaml"),
        student_config_sha256=digest(CONFIG / "student.yaml"),
    )
    marker = work / "daily.json"
    if marker.exists():
        previous = read(marker)
        if previous["settings"] != spec:
            raise ValueError("The output directory belongs to a different run")
        for name, expected in previous["files"].items():
            if digest(work / name) != expected:
                raise ValueError(f"Changed training input: {name}")
        return previous

    parent = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if "arm_tracking" in parent:
        raise ValueError("Train from the base SONIC checkpoint, then add arm tracking for inference")
    actor = parent["policy"] if "policy" in parent else parent["policy_state_dict"]
    critic = parent["critic"] if "critic" in parent else parent["value_state_dict"]
    build(True).load_state_dict(actor, strict=True)
    if "joint_names" in parent and list(parent["joint_names"]) != list(SDKWalk(settings()).names):
        raise ValueError("Controller joint order differs from the robot reference")
    if critic["critic_module.network.0.weight"].shape != (1024, 1395):
        raise ValueError("Incompatible PM01 critic")

    for name in ("assets", "sources"):
        target = work / name
        if not target.exists():
            target.symlink_to(original / name, target_is_directory=True)
        if target.resolve() != (original / name).resolve():
            raise ValueError(f"Unexpected {name} for this run")
    data = work / "data"
    data.mkdir(exist_ok=True)
    cache = work / "converted"
    cache.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(convert, ((r, args.bones, cache, conversion) for r in records)))
    accepted = [r for r in reports if r["quality"]["accepted"]]
    counts = Counter(r["input"]["family"] for r in accepted)
    if set(counts) != {r["family"] for r in records}:
        raise ValueError("No accepted recording for one or more training families")
    library = joblib.load(original / "data/train.pkl", mmap_mode="r")
    weights = {r["key"]: r["weight"] for r in old if r["split"] == "train"}
    if set(weights) != set(library):
        raise ValueError("Original training library and sampling weights differ")
    total = sum(weights.values())
    revised = [{**r, "weight": r["weight"] * (1 - args.mass) / total} if r["key"] in weights else r for r in old]
    for result in accepted:
        r = result["input"]
        library[r["key"]] = joblib.load(cache / (r["key"] + ".pkl"))
        revised.append({**r, "start_frame": "0", "weight": args.mass / (len(counts) * counts[r["family"]])})
    if abs(sum(r["weight"] for r in revised if r["split"] == "train") - 1) > 1e-8:
        raise ValueError("Unnormalized training probabilities")
    temp = data / "train.tmp"
    joblib.dump(library, temp)
    temp.replace(data / "train.pkl")
    write(data / "manifest.json", {**manifest, "clips": revised})
    (work / "distill").mkdir(exist_ok=True)
    temporary = work / "distill/initial.tmp"
    torch.save(dict(policy=actor, critic=critic), temporary)
    temporary.replace(work / "distill/last.pt")
    stage = work / "finetune"
    stage.mkdir(exist_ok=True)
    cfg = OmegaConf.load(CONFIG / "training.yaml")
    cfg.use_wandb = False
    cfg.seed = 20261202
    cfg.num_envs = args.envs
    cfg.algo.config.num_learning_iterations = args.updates
    cfg.algo.config.actor.backbone = OmegaConf.load(CONFIG / "student.yaml")
    cfg.algo.config.actor_learning_rate = args.lr
    cfg.algo.config.adaptive_lr_min = args.lr
    cfg.algo.config.adaptive_lr_max = args.lr
    cfg.trainer._target_ = "pm01.retained_ppo.RetainedTrainer"
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.ActivityCallback"
    OmegaConf.save(cfg, stage / "base.yaml")
    files = {
        str(f.relative_to(work)): digest(f)
        for f in (
            data / "train.pkl",
            data / "manifest.json",
            stage / "base.yaml",
            work / "distill/last.pt",
            work / "assets/sdk_drive.json",
        )
    }
    record = dict(
        settings=spec,
        group="pm01-daily-" + uuid.uuid4().hex[:10],
        files=files,
        new_activities=sorted(r["input"]["key"] for r in accepted),
        retention_weight=args.retention,
        subjects=sorted({r["input"]["subject"] for r in accepted}),
        accepted=dict(counts),
        rejected={
            r["input"]["key"]: r["quality"]["rejection_reasons"] for r in reports if not r["quality"]["accepted"]
        },
        frames=sum(r["frames"] for r in accepted),
    )
    write(marker, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source-work", "work", "bones", "checkpoint"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--index", type=Path, default=Path(__file__).parent / "config/daily_bones.tsv")
    p.add_argument("--updates", type=int, default=1200)
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--retention", type=float, default=0.12)
    p.add_argument("--mass", type=float, default=0.30)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    args = p.parse_args()
    if not (
        0 < args.mass < 1
        and args.retention > 0
        and args.lr > 0
        and min(args.envs, args.workers, args.interval, args.updates) > 0
    ):
        p.error("Sampling fraction must be in (0,1) and training sizes and rates positive")
    for key in ("work", "source_work", "bones", "checkpoint", "index"):
        setattr(args, key, getattr(args, key).resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ["PM01_WORK"] = str(args.work)
    from omegaconf import OmegaConf
    import torch

    from pm01.paths import read

    with (args.work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = prepare(args)
        if args.prepare_only:
            return
        stage = args.work / "finetune"
        ck = stage / "last.pt"
        saved = torch.load(ck, weights_only=True, mmap=True, map_location="cpu")["updates"] if ck.exists() else 0
        if (
            saved == args.updates
            and (stage / "complete.json").exists()
            and read(stage / "complete.json")["updates"] == saved
        ):
            return
        if saved >= args.updates:
            raise ValueError("Invalid training completion marker")
        cfg = OmegaConf.load(stage / "base.yaml")
        cfg.algo.config.num_learning_iterations = args.updates - saved
        OmegaConf.save(cfg, stage / "train.yaml")
        os.environ.update(
            PM01_STAGE="finetune",
            PM01_STAGE_DIR=str(stage),
            PM01_GROUP=state["group"],
            PM01_PROJECT=args.project,
            PM01_SAVE_EVERY=str(args.interval),
            PM01_KEEP_EVERY=str(args.interval),
            PM01_WANDB="1",
            PM01_TOTAL=str(args.updates),
        )
        subprocess.run([sys.executable, "-m", "pm01.ppo"], check=True)
        if read(stage / "complete.json")["updates"] != args.updates or not ck.is_file():
            raise RuntimeError("Trainer exited without the expected final checkpoint")


if __name__ == "__main__":
    main()
