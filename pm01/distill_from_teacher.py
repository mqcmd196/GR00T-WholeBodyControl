"""Distill a saved PM01 teacher from the same G1 initialization as a completed Isaac recipe."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid


def run(args):
    from omegaconf import OmegaConf
    import torch

    from pm01.paths import CONFIG, REPO, digest, read, write

    work, out = args.work, args.out
    recipe = read(work / "recipe.json")["settings"]
    if (
        recipe["backend"] != "isaac"
        or recipe["student_config"] != digest(CONFIG / "student.yaml")
        or recipe["training_config"] != digest(CONFIG / "training.yaml")
    ):
        raise ValueError("This comparison requires the original Isaac student configuration")
    prepared = read(work / "prepared.json")
    for name, expected in prepared.items():
        if digest(work / name) != expected:
            raise ValueError(f"Prepared input changed: {name}")
    config = work / "distill/train.yaml"
    total = args.updates if args.updates is not None else recipe["updates"]["distill"]
    if total < 1:
        raise ValueError("The update count must be positive")
    spec = dict(
        teacher=digest(args.teacher),
        prepared=prepared,
        recipe=recipe,
        config=digest(config),
        sdk_drive=digest(work / "assets/sdk_drive.json"),
        updates=total,
        project=args.project,
        wandb=not args.no_wandb,
    )
    fork = None
    if getattr(args, "fork_update", None) is not None:
        from pm01.stand_entry_replay import fork_spec

        fork = spec["fork"] = fork_spec(work, total, args.fork_update, spec["teacher"], args.stand_entry_replay)
    record_path = out / "distillation.json"
    if record_path.exists():
        record = read(record_path)
        if record["inputs"] != spec:
            raise ValueError("This output directory belongs to a different distillation")
    else:
        if any(path.name != ".lock" for path in out.iterdir()):
            raise ValueError("Use an empty output directory for a new distillation")
        record = dict(inputs=spec, group="pm01-distill-" + uuid.uuid4().hex[:12])
        write(record_path, record)

    teacher = out / "teacher.pt"
    if not teacher.exists():
        tmp = teacher.with_suffix(".copy")
        shutil.copyfile(args.teacher, tmp)
        if digest(tmp) != spec["teacher"]:
            raise ValueError("The teacher changed while copying")
        tmp.replace(teacher)
    if digest(teacher) != spec["teacher"]:
        raise ValueError("The saved teacher differs from the registered input")
    ckpt = out / "last.pt"
    load_options = dict(weights_only=True, map_location="cpu", mmap=True)
    saved = torch.load(ckpt, **load_options) if ckpt.exists() else None
    count = saved["updates"] if saved is not None else 0
    if fork:
        initial = out / "initial.pt"
        if not initial.exists():
            tmp = initial.with_suffix(".copy")
            shutil.copyfile(work / "distill" / f"update-{fork['update']}.pt", tmp)
            if digest(tmp) != fork["checkpoint_sha256"]:
                raise ValueError("Parent checkpoint changed during preparation")
            tmp.replace(initial)
        if digest(initial) != fork["checkpoint_sha256"]:
            raise ValueError("Fork checkpoint changed")
        if saved is not None:
            if count <= fork["update"] or saved.get("entry_counts", {}).get("fork") != fork:
                raise ValueError("Student checkpoint is from a different replay")
            if read(out / f"entry-{count}.json") != saved["entry_counts"]:
                raise ValueError("Student checkpoint counters differ from the saved audit")
    marker = out / "complete.json"
    if marker.exists():
        receipt = read(marker)
        if count != total or receipt["updates"] != total:
            raise ValueError("The student checkpoint differs from its completion record")
        if fork and (receipt["fork"] != fork or receipt["entry_sha256"] != digest(out / f"entry-{count}.json")):
            raise ValueError("The final entry audit changed")
        sha = digest(ckpt)
        if "checkpoint_sha256" in receipt and sha != receipt["checkpoint_sha256"]:
            raise ValueError("The finished student weights changed")
        if "checkpoint_sha256" not in receipt:
            write(marker, {**receipt, "checkpoint_sha256": sha})
        return
    if not 0 <= count < total:
        raise ValueError("Student checkpoint and completion record disagree")
    cfg = OmegaConf.load(config)
    cfg.algo.config.num_learning_iterations = total
    cfg.project_name = args.project
    cfg.use_wandb = not args.no_wandb
    cfg.wandb.wandb_group = record["group"]
    if fork and (out / "train.yaml").exists():
        if (out / "train.yaml").read_text() != OmegaConf.to_yaml(cfg):
            raise ValueError("The prepared fork configuration changed")
    else:
        OmegaConf.save(cfg, out / "train.yaml")
    if args.prepare_only:
        return
    env = dict(
        os.environ,
        PM01_STAGE="distill",
        PM01_STAGE_DIR=str(out),
        PM01_TOTAL=str(total),
        PM01_GROUP=record["group"],
        PM01_SAVE_EVERY=str(args.save_every),
        WANDB_RUN_ID=record["group"],
        WANDB_RESUME="allow",
        PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    subprocess.run(
        [sys.executable, "-m", "pm01.distill", "--teacher", str(teacher)],
        cwd=REPO,
        env=env,
        check=True,
    )
    receipt = read(marker)
    final = torch.load(ckpt, **load_options)
    if receipt["updates"] != total or final["updates"] != total:
        raise RuntimeError("Distillation did not reach its requested update count")
    if fork:
        report = out / f"entry-{total}.json"
        if (
            receipt["fork"] != fork
            or receipt["entry_sha256"] != digest(report)
            or read(report) != final["entry_counts"]
        ):
            raise RuntimeError("Distillation finished without matching entry measurements")
    write(marker, {**receipt, "checkpoint_sha256": digest(ckpt)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Original prepared and trained recipe")
    parser.add_argument("--teacher", type=Path, required=True, help="Selected direct-reference teacher checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Separate student stage directory")
    parser.add_argument("--updates", type=int, help="Defaults to the original student update budget")
    parser.add_argument(
        "--fork-update",
        type=int,
        help="Fork an existing student-only tail, restoring model and optimizer at this cumulative update",
    )
    parser.add_argument(
        "--stand-entry-replay",
        action="store_true",
        help="Start prepared stand-to-walk clips at frame zero with zero velocities in the fork",
    )
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.stand_entry_replay and args.fork_update is None:
        parser.error("--stand-entry-replay requires --fork-update")
    args.work, args.teacher, args.out = args.work.resolve(), args.teacher.resolve(), args.out.resolve()
    if args.save_every < 1 or args.out.is_relative_to(args.work) or args.work.is_relative_to(args.out):
        parser.error("Use a positive checkpoint interval and a separate output directory")
    os.environ["PM01_WORK"] = str(args.work)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
