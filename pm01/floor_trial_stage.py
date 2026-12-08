"""Check a fresh stationary-teacher work directory and verify its own completion."""

import argparse
import os
from pathlib import Path

from omegaconf import OmegaConf
import torch

from pm01.paths import digest, read


def verify(work, *, completed):
    work = work.resolve(strict=True)
    stage = work / "teacher"
    cfg = OmegaConf.load(stage / "train.yaml")
    if (
        Path(os.environ["PM01_WORK"]).resolve() != work
        or Path(os.environ["PM01_STAGE_DIR"]).resolve() != stage
        or Path(cfg.experiment_dir).resolve() != stage
        or Path(cfg.manager_env.commands.motion.motion_lib_cfg.motion_file).resolve() != work / "data/train.pkl"
        or os.environ["PM01_STAGE"] != "teacher"
    ):
        raise ValueError("The training environment, configuration and requested work directory must agree")
    decision = read(work / "decision.json")
    initial = digest(stage / "initial.pt")
    if initial != decision["source_actor_critic_adam_scheduler"]:
        raise ValueError("Unexpected teacher initialization")
    if not completed:
        existing = ("complete.json", "progress.json", "config.yaml", "wandb")
        if any((stage / name).exists() for name in existing) or digest(stage / "last.pt") != initial:
            raise ValueError("A fresh teacher trial needs its own unused output directory")
        if torch.load(stage / "initial.pt", weights_only=True, map_location="cpu", mmap=True)["updates"] != 0:
            raise ValueError("Expected a local update counter starting at zero")
        return
    expected = int(os.environ["PM01_TOTAL"])
    marker = read(stage / "complete.json")
    run_id = os.environ["PM01_GROUP"] + "-teacher"
    if (
        marker["updates"] != expected
        or read(stage / "progress.json")["updates"] != expected
        or marker["wandb_url"].rstrip("/").split("/")[-1] != run_id
        or digest(stage / "last.pt") != digest(stage / f"update-{expected}.pt")
        or digest(stage / "last.pt") == initial
    ):
        raise ValueError("Missing final updates, local checkpoint or completion for this W&B run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--completed", action="store_true")
    args = parser.parse_args()
    verify(args.work, completed=args.completed)
