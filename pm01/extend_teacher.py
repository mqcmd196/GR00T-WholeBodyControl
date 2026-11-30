"""Continue only the raw-data recipe's teacher into a separate checkpoint directory."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid


def extend(args):
    from omegaconf import OmegaConf
    import torch

    from pm01.paths import CONFIG, REPO, digest, read, write

    work, out = args.work, args.out
    recipe = read(work / "recipe.json")["settings"]
    if recipe["backend"] != "isaac" or recipe["training_config"] != digest(CONFIG / "training.yaml"):
        raise ValueError("The continuation needs the same Isaac teacher configuration as its parent")
    source = work / "teacher/last.pt"
    source_step = read(work / "teacher/complete.json")["updates"]
    initial = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    if initial["updates"] != source_step or source_step != recipe["updates"]["teacher"]:
        raise ValueError("Parent checkpoint, completion receipt and recipe disagree")
    prepared = read(work / "prepared.json")
    for name, sha in prepared.items():
        if digest(work / name) != sha:
            raise ValueError(f"Prepared input differs from its receipt: {name}")
    if args.updates <= source_step:
        raise ValueError("--updates must exceed the completed teacher's cumulative update count")
    spec = dict(
        parent=digest(source),
        parent_updates=source_step,
        target=args.updates,
        prepared=prepared,
        recipe=recipe,
        training_config=digest(work / "teacher/train.yaml"),
        sdk_drive=digest(work / "assets/sdk_drive.json"),
        keep_every=args.keep_every,
    )
    plan = out / "continuation.json"
    if plan.exists():
        record = read(plan)
        if record["inputs"] != spec:
            raise ValueError("This output belongs to a different continuation")
    else:
        if any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("Use an empty output directory for a new continuation")
        record = dict(inputs=spec, group="pm01-teacher-" + uuid.uuid4().hex[:12])
        write(plan, record)
    for name in ("initial.pt", "last.pt"):
        path = out / name
        if not path.exists():
            tmp = path.with_suffix(".copy")
            shutil.copyfile(source, tmp)
            if digest(tmp) != spec["parent"]:
                raise ValueError("Parent changed while copying its checkpoint")
            tmp.replace(path)
    if digest(out / "initial.pt") != spec["parent"]:
        raise ValueError("Continuation initial checkpoint differs from the source teacher")
    checkpoint = torch.load(out / "last.pt", weights_only=True, map_location="cpu", mmap=True)
    step = checkpoint["updates"]
    if (
        not {"policy", "critic", "optimizer", "scheduler"} <= checkpoint.keys()
        or not source_step <= step <= args.updates
    ):
        raise ValueError("Invalid PPO continuation state")
    complete = out / "complete.json"
    if complete.exists() and read(complete)["updates"] == step == args.updates:
        return
    if step == args.updates or complete.exists():
        raise ValueError("Checkpoint and completion record disagree")
    cfg = OmegaConf.load(work / "teacher/train.yaml")
    cfg.algo.config.num_learning_iterations = args.updates - step
    cfg.project_name = args.project
    cfg.wandb.wandb_group = record["group"]
    OmegaConf.save(cfg, out / "train.yaml")
    if args.prepare_only:
        return
    env = dict(
        os.environ,
        PM01_STAGE="teacher",
        PM01_STAGE_DIR=str(out),
        PM01_TOTAL=str(args.updates),
        PM01_GROUP=record["group"],
        PM01_PROJECT=args.project,
        PM01_WANDB="0" if args.no_wandb else "1",
        PM01_SAVE_EVERY=str(args.save_every),
        PM01_KEEP_EVERY=str(args.keep_every),
        PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    subprocess.run([sys.executable, "-m", "pm01.ppo"], cwd=REPO, env=env, check=True)
    if not complete.exists() or read(complete)["updates"] != args.updates:
        raise RuntimeError("Teacher exited without the requested cumulative updates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="Completed original recipe")
    parser.add_argument("--out", required=True, type=Path, help="Separate directory for the continued teacher")
    parser.add_argument("--updates", required=True, type=int, help="Cumulative teacher update target")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--keep-every", type=int, default=0, help="Retain a numbered checkpoint at this interval")
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Validate inputs and copy the optimizer checkpoint on CPU"
    )
    args = parser.parse_args()
    if args.save_every < 1 or args.keep_every < 0 or args.keep_every % args.save_every:
        parser.error("--keep-every must be zero or a positive multiple of --save-every")
    args.work, args.out = args.work.resolve(), args.out.resolve()
    if args.out == args.work or args.work in args.out.parents:
        parser.error("--out must be outside the original work directory")
    os.environ["PM01_WORK"] = str(args.work)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extend(args)


if __name__ == "__main__":
    main()
