"""Prepare a matched floor teacher using the Z twist to express its root preview."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf
import torch

from pm01.paths import digest, read, write


def prepare(parent, output):
    if output.exists():
        raise FileExistsError(output)
    initial = parent / "teacher/initial.pt"
    decision = read(parent / "decision.json")
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    backbone = cfg.algo.config.actor.backbone
    if (digest(initial) != decision["source_actor_critic_adam_scheduler"]
            or cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.FloorLiftCallback"
            or backbone._target_ != "pm01.direct_teacher.DirectTeacher" or backbone.get("twist_heading", False)):
        raise ValueError("Expected the original input encoding and matched COM-lift teacher")
    payload = torch.load(initial, weights_only=True, mmap=True, map_location="cpu")
    marker = "actor_module.twist_heading_version"
    if payload["updates"] != 0 or marker in payload["policy"]:
        raise ValueError("Unexpected initial teacher state")
    payload["policy"][marker] = torch.tensor(1)
    backbone.twist_heading = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "trial"
        (stage / "teacher").mkdir(parents=True)
        for name in ("assets", "sources"):
            (stage / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        shutil.copytree(parent / "data", stage / "data")
        for name in ("floor_resets.json", "daily.json", "contact.json", "floor-support.npz", "floor-support.json",
                     "exercise-panel.json", "lying-training-panel.json", "floor-com.npz"):
            shutil.copyfile(parent / name, stage / name)
        dest = stage / "teacher/initial.pt"
        torch.save(payload, dest)
        shutil.copyfile(dest, stage / "teacher/last.pt")
        OmegaConf.save(cfg, stage / "teacher/train.yaml", resolve=False)
        write(stage / "decision.json", dict(source_actor_critic_adam_scheduler=digest(dest),
              parent_teacher=decision["parent_teacher"], unexpanded_initial=decision["unexpanded_initial"],
              control_initial_sha256=digest(initial), updates=decision["updates"]))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    prepare(a.parent, a.output)
