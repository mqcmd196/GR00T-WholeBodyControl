"""Branch a single teacher retention trial from a verified pipeline checkpoint."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from pm01.pipeline import teacher_steps
from pm01.teacher_segments import stage_marker
from pm01.verify_recipe import check_files, require

ORIGINAL_TARGET = 48000
KEEP_EVERY = 2000
SAVE_EVERY = 100
CANDIDATES = ("retain", "delay", "walk", "walk_delay")
ANCHORS = ("anchor18", "anchor20")
WEIGHTS = {"control": 0.0, **dict.fromkeys((*CANDIDATES, *ANCHORS), 0.1)}


def verify_state(path, step):
    import torch

    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(
        all(state.get(key) for key in ("policy", "critic", "optimizer", "scheduler"))
        and state.get("updates") == step
        and state["scheduler"].get("last_epoch") == step,
        f"Invalid teacher or scheduler state at {step}: {path}",
    )


def verify_pipeline(root, parent):
    os.environ.setdefault("PM01_WORK", str(root.resolve() / "direct"))
    from pm01.paths import CONFIG, PACKAGE, digest, read

    work = root / "direct"
    pipeline = read(root / "pipeline.json")
    options = pipeline["options"]
    if "snapshot_sha256" in pipeline:
        require(
            digest(root / "checkout/manifest.json") == pipeline["snapshot_sha256"], "Changed pipeline snapshot"
        )
    for key in ("learning.py", "config/motions.tsv", "config/training.yaml"):
        require(digest(PACKAGE / key) == pipeline["source_sha256"][key], f"Changed source: {key}")
    receipt = root / "receipts/prepare.json"
    hashes = {receipt.name: digest(receipt)}
    files = read(receipt)["files"]
    inputs = ("data/train.pkl", "data/validation.pkl", "data/manifest.json", "assets/g1_policy.pt")
    expected = (*inputs, "recipe.json", "prepared.json", "assets/sdk_drive.json")
    check_files(root, files, [f"direct/{key}" for key in expected])
    prepared = read(work / "prepared.json")
    require(prepared == {key: files[f"direct/{key}"] for key in inputs}, "Invalid prepared inputs")
    record = read(work / "recipe.json")
    recipe = record["settings"]
    require(
        recipe["profile"] == "full"
        and recipe["backend"] == "isaac"
        and recipe["updates"]["teacher"] == options["teacher_target"] == ORIGINAL_TARGET
        and recipe["training_config"] == digest(CONFIG / "training.yaml")
        and recipe["motion_index"] == digest(CONFIG / "motions.tsv"),
        "Expected the original full 48000-update Isaac teacher recipe",
    )
    for end in (12000, 24000):
        receipt = root / "receipts" / f"teacher-{end}.json"
        hashes[receipt.name] = digest(receipt)
        stage = read(receipt)
        marker = "direct/teacher/" + stage_marker("teacher", end, ORIGINAL_TARGET)
        expected = [marker]
        for step in teacher_steps(end):
            expected.extend([f"direct/teacher/update-{step}.pt", f"reports/teacher/sdk-{step}.json"])
        check_files(root, stage["files"], expected)
        saved = read(root / marker)
        require(
            saved["updates"] == stage["audit"]["updates"] == end
            and saved["target"] == stage["audit"]["target"] == ORIGINAL_TARGET
            and saved["checkpoint_sha256"] == stage["files"][f"direct/teacher/update-{end}.pt"],
            f"Inconsistent teacher boundary: {end}",
        )
    source = f"direct/teacher/update-{parent}.pt"
    parent_sha = stage["files"][source]
    report = read(root / f"reports/teacher/sdk-{parent}.json")
    require(
        report["teacher_sha256"] == parent_sha
        and report["library_sha256"] == prepared["data/validation.pkl"]
        and report["independent_test_used"] is False,
        "Wrong parent validation inputs",
    )
    verify_state(root / source, parent)
    return dict(
        pipeline_sha256=digest(root / "pipeline.json"),
        receipts_sha256=hashes,
        prepared=prepared,
        recipe=recipe,
        training_config=digest(work / "teacher/train.yaml"),
        sdk_drive=files["direct/assets/sdk_drive.json"],
        parent=parent_sha,
        parent_updates=parent,
        parent_group=record["group"],
        parent_project=options["project"],
    )


def verify_anchor_parent(pipeline, walk_delay, project):
    """Verify the 18k source and the complete walk_delay branch before using its 20k checkpoint."""
    from pm01.compare_retention import verify_restart
    from pm01.pipeline import digest

    origin = verify_pipeline(pipeline, 18000)
    hashes = verify_restart(walk_delay, trial_inputs(origin, "walk_delay", 24000, project))
    return dict(
        origin,
        parent=hashes["20000"],
        parent_updates=20000,
        origin_18k=origin["parent"],
        walk_delay_plan_sha256=digest(walk_delay / "continuation.json"),
        walk_delay_complete_sha256=digest(walk_delay / "complete.json"),
    )


def trial_inputs(parent, arm, target, project):
    expected = 20000 if arm in ANCHORS else 18000
    require(parent["parent_updates"] == expected, f"Expected a {expected}-update parent for {arm}")
    inputs = dict(
        **parent,
        arm=arm,
        retention_weight=WEIGHTS[arm],
        target=target,
        save_every=SAVE_EVERY,
        keep_every=KEEP_EVERY,
        project=project,
    )
    if arm in ANCHORS:
        inputs.update(
            anchor=parent["origin_18k"] if arm == "anchor18" else parent["parent"],
            anchor_updates=18000 if arm == "anchor18" else 20000,
        )
    return inputs


def trial_config(work, inputs, group):
    from omegaconf import OmegaConf

    from pm01.paths import CONFIG

    original = OmegaConf.load(CONFIG / "training.yaml")
    original.algo.config.num_learning_iterations = 12000
    original.num_envs = inputs["recipe"]["num_envs"]
    original.seed = inputs["recipe"]["seed"]
    original.use_wandb = False
    original.project_name = inputs["parent_project"]
    original.wandb.wandb_group = inputs["parent_group"]
    cfg = OmegaConf.load(work / "teacher/train.yaml")
    require(OmegaConf.to_container(cfg) == OmegaConf.to_container(original), "Changed parent train.yaml")
    remaining = inputs["target"] - inputs["parent_updates"]
    cfg.algo.config.num_learning_iterations = remaining
    cfg.trainer._target_ = "pm01.teacher_retention.RetentionTrainer"
    cfg.max_retries = 0
    cfg.project_name = inputs["project"]
    cfg.wandb.wandb_group = group
    require(
        cfg.callbacks.checkpoint._target_ == "pm01.learning.StageCallback"
        and cfg.algo.trl.num_total_batches == remaining
        and cfg.algo.trl.lr_scheduler_type == "constant",
        "Unexpected teacher callback or schedule",
    )
    return OmegaConf.to_yaml(cfg)


def trial(args):
    from pm01.paths import REPO, digest, read, write

    work, out = args.pipeline / "direct", args.out
    plan = out / "continuation.json"
    started = out / ".started"
    complete = out / "complete.json"
    require(
        not any(path.exists() for path in (started, complete, out / "progress.json"))
        and not any(out.glob("update-*.pt")),
        "Trial already started; retries are disabled",
    )
    if args.arm in ANCHORS:
        parent = verify_anchor_parent(args.pipeline, args.walk_delay, args.project)
        source = args.walk_delay / "update-20000.pt"
    else:
        parent = verify_pipeline(args.pipeline, args.parent)
        source = work / f"teacher/update-{args.parent}.pt"
    inputs = trial_inputs(parent, args.arm, args.target, args.project)
    copies = {"initial.pt": (source, inputs["parent"]), "last.pt": (source, inputs["parent"])}
    if args.arm in ANCHORS:
        anchor = work / "teacher/update-18000.pt" if args.arm == "anchor18" else source
        copies["anchor.pt"] = (anchor, inputs["anchor"])
    config = out / "train.yaml"
    if plan.exists():
        record = read(plan)
        require(record["inputs"] == inputs, "Different trial or changed inputs")
        group = record["group"]
        require(config.read_text() == trial_config(work, inputs, group), "Changed trial train.yaml")
    else:
        require(not any(path.name != ".lock" for path in out.iterdir()), "Expected an empty trial directory")
        group = f"pm01-{args.arm}-{uuid.uuid4().hex[:12]}"
        config.write_text(trial_config(work, inputs, group))
        for name, (checkpoint, _) in copies.items():
            shutil.copyfile(checkpoint, out / name)
    for name, (_, expected) in copies.items():
        path = out / name
        require(
            path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1 and digest(path) == expected,
            f"Changed {name}",
        )
    if not plan.exists():
        write(plan, dict(inputs=inputs, group=group))
    if args.prepare_only:
        return
    env = dict(
        os.environ,
        PM01_WORK=str(work),
        PM01_STAGE="teacher",
        PM01_STAGE_DIR=str(out),
        PM01_TOTAL=str(args.target),
        PM01_GROUP=group,
        WANDB_RUN_GROUP=group,
        PM01_PROJECT=args.project,
        PM01_WANDB="1",
        PM01_SAVE_EVERY=str(SAVE_EVERY),
        PM01_KEEP_EVERY=str(KEEP_EVERY),
        PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    env.pop("PM01_TEACHER_SEGMENT", None)
    plan_sha = digest(plan)
    started.touch(exist_ok=False)
    subprocess.run([sys.executable, "-m", "pm01.ppo"], cwd=REPO, env=env, check=True)
    require(digest(plan) == plan_sha, "Changed trial plan")
    require(complete.is_file() and read(complete)["updates"] == args.target, "Missing teacher completion")
    verify_state(out / "last.pt", args.target)
    checkpoints = {}
    for step in range(args.parent + KEEP_EVERY, args.target + 1, KEEP_EVERY):
        path = out / f"update-{step}.pt"
        verify_state(path, step)
        checkpoints[str(step)] = digest(path)
    final_sha = digest(out / "last.pt")
    require(final_sha == checkpoints[str(args.target)], "Final teacher checkpoint mismatch")
    write(
        complete,
        dict(
            **read(complete),
            checkpoint_sha256=final_sha,
            checkpoints_sha256=checkpoints,
            continuation_sha256=plan_sha,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=int, choices=(18000, 20000), required=True, help="Teacher update count")
    parser.add_argument("--walk-delay", type=Path, help="Completed walk_delay trial for the 20000-update restart")
    parser.add_argument("--target", type=int, choices=(24000,), required=True, help="Cumulative update target")
    parser.add_argument("--arm", choices=WEIGHTS, required=True)
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Check and copy inputs on CPU without training"
    )
    args = parser.parse_args()
    args.pipeline, args.out = args.pipeline.resolve(), args.out.resolve()
    if args.arm in ANCHORS:
        if args.parent != 20000 or args.walk_delay is None:
            parser.error("anchor18 and anchor20 require --parent 20000 and --walk-delay")
        args.walk_delay = args.walk_delay.resolve()
        if args.out.is_relative_to(args.walk_delay) or args.walk_delay.is_relative_to(args.out):
            parser.error("--out and --walk-delay must be separate directories")
    elif args.parent != 18000 or args.walk_delay is not None:
        parser.error("The original arms require --parent 18000 without --walk-delay")
    if args.out.is_relative_to(args.pipeline) or args.pipeline.is_relative_to(args.out):
        parser.error("--out and --pipeline must be separate directories")
    os.environ["PM01_WORK"] = str(args.pipeline / "direct")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial(args)


if __name__ == "__main__":
    main()
