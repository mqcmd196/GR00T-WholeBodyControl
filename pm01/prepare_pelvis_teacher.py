"""Add simulated pelvis height and vertical speed to a direct teacher from its local starting checkpoint."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf
import torch
from torch.nn.functional import pad

from pm01.paths import digest, read, write

FIRST = "actor_module.network.0.weight"
VERSION = "actor_module.pelvis_state_version"


def widen_checkpoint(checkpoint):
    """Preserve the original network and Adam history; add two initially inert input columns."""
    weights = checkpoint["policy"]
    first = weights[FIRST]
    if first.shape[1] != 1410 or VERSION in weights or checkpoint["updates"] != 0:
        raise ValueError("Expected the unmodified direct teacher at a local trial start")
    optimizer = checkpoint["optimizer"]
    moments = [s for s in optimizer["state"].values()
               if "exp_avg" in s and s["exp_avg"].shape == first.shape]
    if len(moments) != 1:
        raise ValueError("Could not uniquely identify the direct teacher input layer in Adam")
    slot = moments[0]
    if slot["exp_avg_sq"].shape != first.shape:
        raise ValueError("Unexpected Adam second moment shape")
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key in slot:
            slot[key] = pad(slot[key], (0, 2))
    weights[FIRST] = pad(first, (0, 2))
    weights[VERSION] = torch.tensor(1)


def prepare(parent, output):
    parent, output = parent.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    source = parent / "teacher/initial.pt"
    control = read(parent / "decision.json")
    if digest(source) != control["source_actor_critic_adam_scheduler"]:
        raise ValueError("Control decision and initial checkpoint differ")
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    backbone = cfg.algo.config.actor.backbone
    if (backbone._target_ != "pm01.direct_teacher.DirectTeacher"
            or cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.FloorSupportCallback"):
        raise ValueError("Expected a direct floor teacher with measured support accounting")
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.PelvisFloorCallback"
    backbone.measured_pelvis = True
    cfg.manager_env.observations.tokenizer.measured_pelvis_vertical = {
        "_target_": "isaaclab.managers.ObservationTermCfg",
        "func": "pm01.direct_teacher_observations:measured_pelvis_vertical",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        (stage / "teacher").mkdir(parents=True)
        for name in ("assets", "sources"):
            (stage / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        shutil.copytree(parent / "data", stage / "data")
        for name in ("floor_resets.json", "daily.json", "contact.json", "floor-support.npz", "floor-support.json",
                     "lying-training-panel.json", "mirror-loads.json"):
            shutil.copyfile(parent / name, stage / name)
        checkpoint = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
        widen_checkpoint(checkpoint)
        dest = stage / "teacher/initial.pt"
        torch.save(checkpoint, dest)
        shutil.copyfile(dest, stage / "teacher/last.pt")
        OmegaConf.save(cfg, stage / "teacher/train.yaml", resolve=False)
        write(stage / "decision.json", dict(source_actor_critic_adam_scheduler=digest(dest),
                                            unexpanded_initial=digest(source),
                                            parent_teacher=control["parent_teacher"],
                                            updates=cfg.algo.config.num_learning_iterations,
                                            independent_test_used=False))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.parent, args.output)
