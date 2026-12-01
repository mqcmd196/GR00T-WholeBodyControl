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
    prepared = read(work / "prepared.json")
    for name, sha in prepared.items():
        if digest(work / name) != sha:
            raise ValueError(f"Prepared input differs from its receipt: {name}")
    spec = dict(
        prepared=prepared,
        recipe=recipe,
        training_config=digest(work / "teacher/train.yaml"),
        sdk_drive=digest(work / "assets/sdk_drive.json"),
    )
    parent = work / "teacher"
    expected_step = recipe["updates"]["teacher"]
    parent_delay = "original"
    walk_sampling = None
    parent_windows = None
    if args.from_continuation:
        origin = digest(parent / "last.pt")
        parent = args.from_continuation
        previous = read(parent / "continuation.json")["inputs"]
        if (
            previous.get("root_teacher", previous["parent"]) != origin
            or any(previous[key] != value for key, value in spec.items())
            or digest(parent / "initial.pt") != previous["parent"]
        ):
            raise ValueError("The completed continuation belongs to different teacher inputs")
        spec["root_teacher"] = origin
        expected_step = previous["target"]
        parent_delay = previous.get("delay_profile", "original")
        walk_sampling = previous.get("walk_sampling")
        parent_windows = previous.get("walk_windows")
    source = parent / "last.pt"
    receipt = read(parent / "complete.json")
    source_step = receipt["updates"]
    parent_digest = digest(source)
    if "checkpoint_sha256" in receipt and receipt["checkpoint_sha256"] != parent_digest:
        raise ValueError("The parent teacher differs from its completion record")
    initial = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    if initial["updates"] != source_step or source_step != expected_step:
        raise ValueError("Parent checkpoint, completion receipt and declared target disagree")
    if args.updates <= source_step:
        raise ValueError("--updates must exceed the completed teacher's cumulative update count")
    spec.update(parent=parent_digest, parent_updates=source_step, target=args.updates, keep_every=args.keep_every)
    if (args.delay_profile or parent_delay) == "uniform":
        spec["delay_profile"] = "uniform"
    windows = getattr(args, "walk_windows", None)
    if windows is not None:
        windows = windows.resolve()
        receipt = read(windows / "extension.json")
        if (receipt["inputs"]["parent"] != prepared or set(receipt["files"]) != {"train.pkl", "manifest.json"}
                or any(digest(windows / k) != v for k, v in receipt["files"].items())
                or digest(windows / "windows.json") != receipt["inputs"]["windows_sha256"]):
            raise ValueError("Walking extension differs from its frozen data or original recipe")
        if parent_windows and parent_windows != receipt:
            raise ValueError("Cannot replace the walking library of a resumed continuation")
        if walk_sampling or args.walk_scores:
            raise ValueError("Walking expansion and failure reweighting require separate comparisons")
        spec["walk_windows"] = receipt
    elif parent_windows:
        raise ValueError("Supply --walk-windows for this expanded-data parent")
    if args.walk_scores:
        from pm01.walk_sampling import sampling_weights, training_walks

        scores = read(args.walk_scores)
        if (scores["checkpoint_sha256"] != parent_digest
                or scores["train_sha256"] != prepared["data/train.pkl"]
                or scores["manifest_sha256"] != prepared["data/manifest.json"]):
            raise ValueError("Walking scores must come from this parent and its training set")
        base = training_walks(read(work / "data/manifest.json"))
        weights = sampling_weights(base, scores["cases"])
        if weights != scores["weights"] or weights == base:
            raise ValueError("Walking scores do not support the proposed sampling distribution")
        walk_sampling = dict(weights=weights, scores_sha256=digest(args.walk_scores), teacher_sha256=parent_digest)
    if walk_sampling:
        spec["walk_sampling"] = walk_sampling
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
    if complete.exists():
        receipt = read(complete)
        if receipt["updates"] != step or step != args.updates:
            raise ValueError("Checkpoint and completion record disagree")
        if "checkpoint_sha256" in receipt and digest(out / "last.pt") != receipt["checkpoint_sha256"]:
            raise ValueError("Completed teacher checkpoint changed")
        return
    if step == args.updates:
        raise ValueError("Checkpoint and completion record disagree")
    cfg = OmegaConf.load(work / "teacher/train.yaml")
    cfg.algo.config.num_learning_iterations = args.updates - step
    if windows is not None:
        cfg.manager_env.commands.motion.motion_lib_cfg.motion_file = "${oc.env:PM01_WALK_DATA}/train.pkl"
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
    if windows is not None:
        env["PM01_WALK_DATA"] = str(windows)
    subprocess.run([sys.executable, "-m", "pm01.ppo"], cwd=REPO, env=env, check=True)
    if not complete.exists() or read(complete)["updates"] != args.updates:
        raise RuntimeError("Teacher exited without the requested cumulative updates")
    write(complete, {**read(complete), "checkpoint_sha256": digest(out / "last.pt")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="Completed original recipe")
    parser.add_argument("--out", required=True, type=Path, help="Separate directory for the continued teacher")
    parser.add_argument("--from-continuation", type=Path, help="Resume the final checkpoint of a completed continuation")
    parser.add_argument(
        "--delay-profile", choices=("original", "uniform"),
        help="Episode probabilities for 0, 20 and 40 ms: 50/30/20%% or equal thirds (default: inherit)",
    )
    parser.add_argument("--updates", required=True, type=int, help="Cumulative teacher update target")
    parser.add_argument("--walk-windows", type=Path, help="Use a training library prepared by pm01.walk_windows")
    parser.add_argument("--walk-scores", type=Path,
                        help="Allocate the existing walking budget using this parent's pm01.walk_sampling scores")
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
    if args.from_continuation:
        args.from_continuation = args.from_continuation.resolve()
        if args.out.is_relative_to(args.from_continuation) or args.from_continuation.is_relative_to(args.out):
            parser.error("--out and --from-continuation must be separate directories")
    os.environ["PM01_WORK"] = str(args.work)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        extend(args)


if __name__ == "__main__":
    main()
