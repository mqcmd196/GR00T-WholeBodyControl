"""Run the PM01 simulation training recipe from original motion inputs."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import uuid

STAGES = ("prepare", "teacher", "distill", "finetune", "evaluate")


def run(args):
    from omegaconf import OmegaConf

    from pm01.paths import ASSETS, CONFIG, DATA, REPO, WORK, digest, read, write
    from pm01.sources import G1_SHA
    from pm01.teacher_segments import stage_marker, teacher_target

    integration = args.integrate_distilled is not None
    if integration:
        if args.through != "evaluate" or (WORK / "finetune").exists():
            raise ValueError("Distilled integration requires --through evaluate and no PPO directory")
        for name in ("recipe.json", "prepared.json", "distill/complete.json", "distill/last.pt"):
            if not (WORK / name).is_file():
                raise ValueError(f"Distilled integration requires completed training inputs: {name}")
    elif (WORK / "evaluation/distill-sdk.json").exists():
        raise ValueError("Use --integrate-distilled here or run PPO in a separate work directory")
    counts = (2, 2, 2) if args.profile == "smoke" else (48000, 8000, 6000)
    counts = dict(zip(STAGES[1:4], counts))
    counts.update(
        {
            s: getattr(args, s + "_updates")
            for s in counts
            if getattr(args, s + "_updates") is not None
        }
    )
    teacher_stop = teacher_target(counts["teacher"], args.teacher_until, args.backend, args.through)
    num_envs = args.envs or (
        2 if args.backend == "sdk" else 32 if args.profile == "smoke" else 1024
    )
    if min(*counts.values(), num_envs, args.workers, args.save_every) < 1:
        raise ValueError("Training sizes must be positive")
    spec = dict(
        profile=args.profile,
        backend=args.backend,
        updates=counts,
        num_envs=num_envs,
        seed=args.seed,
        motion_index=digest(CONFIG / "motions.tsv"),
        g1_sha256=G1_SHA,
        physics_profiles="sdk-drive-and-viscosity-v1"
        if args.backend == "isaac"
        else "serial-sdk-v1",
        training_config=digest(CONFIG / "training.yaml"),
        student_config=digest(CONFIG / "student.yaml"),
    )
    recipe = WORK / "recipe.json"
    if recipe.exists():
        existing = read(recipe)
        existing["settings"].setdefault("backend", "isaac")
        if existing["settings"]["backend"] == "sdk":
            existing["settings"].setdefault("physics_profiles", "serial-sdk-v1")
        if existing["settings"] != spec:
            raise ValueError("This work directory belongs to a different training recipe")
        if read(recipe) != existing:
            write(recipe, existing)
    if not recipe.exists():
        write(recipe, dict(settings=spec, group="pm01-" + uuid.uuid4().hex[:12]))
    record = read(recipe)
    group = record["group"]
    fixed_teacher = "teacher_selection_sha256" in record
    if fixed_teacher != (WORK / "teacher/selection.json").exists():
        raise ValueError("Inconsistent teacher selection and recipe")
    if fixed_teacher and (args.teacher_until is not None or args.through == "teacher"):
        raise ValueError("A selected teacher is fixed. Resume training in its original workspace.")
    if fixed_teacher:
        from pm01.select_teacher import check_selection

        check_selection(WORK, record)
    os.environ.update(
        PM01_GROUP=group,
        # Child trainers which use the W&B default should join the same recipe.
        WANDB_RUN_GROUP=group,
        PM01_SAVE_EVERY=str(args.save_every),
        PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )
    if not (WORK / "prepared.json").exists():
        from pm01.motions import prepare as motions
        from pm01.sources import prepare

        prepare(args.checkpoint, args.gmr_source, bool(args.sdk))
        motions(args.bones, args.lafan, args.profile, args.workers)
        write(
            WORK / "prepared.json",
            {
                str(p.relative_to(WORK)): digest(p)
                for p in (
                    DATA / "train.pkl",
                    DATA / "validation.pkl",
                    DATA / "manifest.json",
                    ASSETS / "g1_policy.pt",
                )
            },
        )
    for path, sha in read(WORK / "prepared.json").items():
        if digest(WORK / path) != sha:
            raise ValueError(f"Prepared artifact changed: {path}")
    # Kit bundles its own native libraries. Read the MuJoCo model before Isaac starts.
    from pm01.sources import sdk_drive

    sdk_drive()
    if args.through == "prepare":
        return
    for stage, total in counts.items():
        if integration and stage == "finetune":
            continue
        if stage == "teacher" and fixed_teacher:
            check_selection(WORK, record)
            continue
        import torch

        out = WORK / stage
        out.mkdir(exist_ok=True)
        os.environ.update(PM01_STAGE=stage, PM01_STAGE_DIR=str(out), PM01_TOTAL=str(total))
        stop = teacher_stop if stage == "teacher" else total
        marker = out / stage_marker(stage, stop, total)
        os.environ.pop("PM01_TEACHER_SEGMENT", None)
        if stop != total:
            os.environ["PM01_TEACHER_SEGMENT"] = str(stop)
            if (out / "complete.json").exists():
                raise ValueError("The full teacher has already finished")
        ckpt = out / "last.pt"
        saved = (
            torch.load(ckpt, weights_only=True, map_location="cpu", mmap=True)["updates"]
            if ckpt.exists()
            else 0
        )
        if stage == "teacher" and 0 < saved < total:
            prior = out / stage_marker(stage, saved, total)
            if prior.is_file():
                completed = read(prior)
                if (completed["updates"], completed["target"], completed["checkpoint_sha256"]) != (
                    saved, total, digest(ckpt)
                ):
                    raise ValueError("Changed teacher checkpoint at a segment boundary")
        if integration and (saved != stop or not marker.is_file()):
            raise ValueError(f"Refusing to start {stage} during distilled integration")
        if saved != stop or not marker.exists():
            if saved >= stop or marker.exists():
                raise ValueError(f"Invalid completion record for {stage}")
            cfg = OmegaConf.load(CONFIG / "training.yaml")
            cfg.algo.config.num_learning_iterations = stop - saved
            cfg.num_envs = num_envs
            cfg.seed = args.seed
            cfg.use_wandb = stage == "distill" and not args.no_wandb
            os.environ["PM01_WANDB"] = "0" if args.no_wandb else "1"
            os.environ["PM01_PROJECT"] = args.project
            cfg.project_name = args.project
            cfg.wandb.wandb_group = group
            if stage == "finetune":
                cfg.algo.config.actor.backbone = OmegaConf.load(CONFIG / "student.yaml")
                cfg.algo.config.actor_learning_rate = 1e-5
            OmegaConf.save(cfg, out / "train.yaml")
            cmd = ["-m", "pm01.distill"] if stage == "distill" else ["-m", "pm01.ppo"]
            if args.backend == "sdk":
                from pm01.sdk_training import train

                train(
                    stage,
                    total,
                    num_envs,
                    out,
                    group,
                    args.project,
                    not args.no_wandb,
                    args.seed,
                    args.save_every,
                )
            else:
                subprocess.run([sys.executable, *cmd], cwd=REPO, check=True)
        if not ckpt.exists() or not marker.exists() or read(marker)["updates"] != stop:
            raise RuntimeError(
                f"{stage} exited without its expected checkpoint and completion record"
            )
        if stop != total:
            receipt = read(marker)
            if receipt["target"] != total or receipt["checkpoint_sha256"] != digest(ckpt):
                raise ValueError("Teacher segment does not match its saved checkpoint")
        if args.through == stage:
            return
    from pm01.verify_recipe import StaleEvaluation, selection

    marker = WORK / "evaluation/complete.json"
    try:
        selection(WORK, distilled_only=integration)
        if integration and digest(args.integrate_distilled) != digest(WORK / "evaluation/distill-sdk.json"):
            raise ValueError("Use the original standalone SDK report for this work directory")
    except (FileNotFoundError, StaleEvaluation):
        from pm01.validation import finish

        finish(WORK, group, args.project, args.no_wandb, distill_report=args.integrate_distilled)
        selection(WORK, distilled_only=integration)
    if args.features == "all":
        from pm01.all_modes import run as all_modes

        all_modes(args)
    if args.speed_teacher:
        from pm01.speed_pipeline import run as speed_pipeline

        speed_pipeline(args)
    if args.arm_height_output:
        from pm01.arm_bundle import package

        selected_policy = WORK / read(marker)["selected"] / "last.pt"
        package(WORK, args.arm_height_output, selected_policy)

    speed_status = WORK / "speed_teacher/running-source.json"
    teacher_selection = WORK / "speed_teacher/teacher_selection.json"
    if (
        args.speed_teacher
        and speed_status.is_file()
        and read(speed_status)["accepted"]
        and read(teacher_selection)["teacher_passed"]
        and read(teacher_selection)["teacher_sha256"] == read(speed_status)["prior_sha256"]
    ):
        from pm01.run_course import prepare_command_calibration, prepare_course

        if args.arm_height_output:
            bundle = args.arm_height_output
            policy = bundle / "controller/last.pt"
            references = bundle / "references"
        else:
            bundle = WORK
            policy = WORK / read(marker)["selected"] / "last.pt"
            references = WORK / "speed_teacher"
        packed = references / "run-2p2.npz"
        course = references / "run-course.json"
        prepare_course(bundle, policy, packed, course)
        prepare_command_calibration(bundle, policy, packed, course)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--bones", type=Path, required=True, help="Root containing g1/csv")
    p.add_argument("--lafan", type=Path, required=True, help="Original lafan1.zip")
    p.add_argument("--checkpoint", type=Path, help="Optional local public G1 release")
    p.add_argument("--description", type=Path)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--gmr-source", type=str)
    p.add_argument("--profile", choices=("smoke", "full"), default="full")
    p.add_argument("--through", choices=STAGES, default="evaluate")
    p.add_argument("--backend", choices=("isaac", "sdk"), default="isaac")
    p.add_argument("--envs", type=int)
    p.add_argument(
        "--teacher-until", type=int, help="Cumulative Isaac teacher update to stop at in this job"
    )
    p.add_argument(
        "--arm-height-output", type=Path,
        help="Also package the selected controller with PM01 distal arm feedback in this directory",
    )
    p.add_argument(
        "--integrate-distilled", type=Path, metavar="SDK_REPORT",
        help="Export and integrate a finished student using its standalone SDK evaluation, skipping PPO",
    )
    p.add_argument("--features", choices=("robot", "all"), default="robot")
    p.add_argument(
        "--pico-preview", action="store_true",
        help="Also fit and compare the 60 ms PICO-format predictor on the selected SONIC student",
    )
    p.add_argument(
        "--speed-teacher",
        action="store_true",
        help="Also build and score a velocity teacher from the released EngineAI walking policy",
    )
    p.add_argument(
        "--native-gait",
        type=Path,
        help="Optional SDK checkout containing the official MNN gait and configs",
    )
    p.add_argument("--smpl-dir", type=Path, help="BONES SMPL-24 recordings paired with the G1 CSVs")
    p.add_argument("--planner", type=Path, help="Local copy of public planner_sonic.onnx")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    for stage in STAGES[1:4]:
        p.add_argument("--" + stage + "-updates", type=int)
    a = p.parse_args()
    if a.pico_preview and a.features != "all":
        p.error("--pico-preview requires --features all")
    if a.features == "all" and a.smpl_dir is None:
        p.error("--features all needs --smpl-dir pointing to the released paired BONES SMPL data")
    a.work = a.work.resolve()
    a.work.mkdir(parents=True, exist_ok=True)
    os.environ["PM01_WORK"] = str(a.work)
    for name in ("sdk", "description"):
        if getattr(a, name):
            os.environ["PM01_" + name.upper()] = str(getattr(a, name).resolve())
    with (a.work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
