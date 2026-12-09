"""Prepare an otherwise matched teacher trial from an existing measured-pelvis teacher directory."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from pm01.paths import digest, read, write


def prepare(parent, output):
    parent, output = parent.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    decision = read(parent / "decision.json")
    initial = parent / "teacher/initial.pt"
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    callback = cfg.callbacks.checkpoint
    if (digest(initial) != decision["source_actor_critic_adam_scheduler"]
            or callback._target_ != "pm01.retained_ppo.PelvisFloorCallback"
            or not cfg.algo.config.actor.backbone.measured_pelvis or cfg.algo.config.num_learning_iterations != 2400):
        raise ValueError("Expected a verified 2400-update measured-pelvis floor teacher")
    callback._target_ = "pm01.retained_ppo.FadingPelvisSupportCallback"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "trial"
        (work / "teacher").mkdir(parents=True)
        for name in ("assets", "sources"):
            (work / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        shutil.copytree(parent / "data", work / "data")
        for name in ("daily.json", "contact.json", "floor_resets.json", "lying-training-panel.json",
                     "floor-support.json", "floor-support.npz", "mirror-loads.json"):
            shutil.copyfile(parent / name, work / name)
        for name in ("initial.pt", "last.pt"):
            shutil.copyfile(initial, work / "teacher" / name)
        OmegaConf.save(cfg, work / "teacher/train.yaml", resolve=False)
        write(work / "decision.json", {k:decision[k] for k in (
            "source_actor_critic_adam_scheduler", "parent_teacher", "unexpanded_initial", "updates")})
        work.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.parent, args.output)
