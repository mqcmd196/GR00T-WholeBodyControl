"""Prepare a matched floor trial with support clearance preserved during stationary resets."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from pm01.floor_reset_geometry import ground_clearances
from pm01.multimotion_audit import MotionAudit
from pm01.paths import read, write, digest


def prepare(parent, output):
    if output.exists():
        raise FileExistsError(output)
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    initial = parent / "teacher/initial.pt"
    origin = read(parent / "decision.json")
    cb = cfg.callbacks.checkpoint
    if (cb._target_ != "pm01.retained_ppo.FloorLiftCallback" or not cfg.algo.config.actor.backbone.twist_heading
            or digest(initial) != origin["source_actor_critic_adam_scheduler"]):
        raise ValueError("Expected the verified Z-twist floor teacher and its initial optimizer state")
    cb._target_ = "pm01.retained_ppo.FloorClearanceCallback"
    panel, resets = parent / "lying-training-panel.json", parent / "floor_resets.json"
    measured = ground_clearances(MotionAudit(parent / "assets"), panel, resets)
    targets = {k: {str(t): gap for t, (_, gap) in poses.items()} for k, poses in measured.items() if poses}
    if not targets:
        raise ValueError("Missing qualified stationary floor references")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "trial"
        (stage / "teacher").mkdir(parents=True)
        for n in ("assets", "sources"):
            (stage / n).symlink_to((parent / n).resolve(strict=True), target_is_directory=True)
        shutil.copytree(parent / "data", stage / "data")
        for n in ("floor_resets.json", "daily.json", "contact.json", "floor-support.npz", "floor-support.json",
                  "exercise-panel.json", "lying-training-panel.json", "floor-com.npz"):
            shutil.copyfile(parent / n, stage / n)
        write(stage / "stationary-clearances.json", dict(panel=digest(panel), resets=digest(resets), targets=targets))
        for n in ("initial.pt", "last.pt"):
            shutil.copyfile(initial, stage / "teacher" / n)
        OmegaConf.save(cfg, stage / "teacher/train.yaml", resolve=False)
        write(stage / "decision.json", {k: origin[k] for k in ("source_actor_critic_adam_scheduler",
                    "unexpanded_initial", "parent_teacher", "updates")})
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.parent, args.output)
