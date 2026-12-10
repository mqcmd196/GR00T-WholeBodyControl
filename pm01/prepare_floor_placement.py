"""Prepare the collision-clearance teacher with COM-to-ankle placement during ascent."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from pm01.floor_foot_balance import table
from pm01.paths import digest, read, write


def prepare(parent, output):
    parent, output = parent.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    lift = cfg.manager_env.rewards.floor_com_lift
    cb = cfg.callbacks.checkpoint
    decision = read(parent / "decision.json")
    initial = parent / "teacher/initial.pt"
    if (digest(initial) != decision["source_actor_critic_adam_scheduler"]
            or cb._target_ != "pm01.retained_ppo.FloorClearanceCallback"
            or lift.func != "pm01.floor_com_lift:upward_com_tracking" or lift.weight != 1):
        raise ValueError("Expected the initialized, floor-clearance-corrected ascent teacher")
    cb._target_ = "pm01.retained_ppo.FloorPlacementCallback"
    lift.func = "pm01.floor_foot_balance:placement_weighted_lift"
    lift.params.width = .10
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "trial"
        (stage / "teacher").mkdir(parents=True)
        for name in ("assets", "sources"):
            (stage / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        shutil.copytree(parent / "data", stage / "data")
        for name in ("contact.json", "daily.json", "floor_resets.json", "stationary-clearances.json",
                     "lying-training-panel.json", "exercise-panel.json", "floor-com.npz",
                     "floor-support.json", "floor-support.npz"):
            shutil.copyfile(parent / name, stage / name)
        table(stage / "lying-training-panel.json", stage / "assets", stage / "floor-com.npz", stage / "floor-com-ankles.npz")
        for name in ("initial.pt", "last.pt"):
            shutil.copyfile(initial, stage / "teacher" / name)
        OmegaConf.save(cfg, stage / "teacher/train.yaml", resolve=False)
        write(stage / "decision.json", {k: decision[k] for k in (
            "source_actor_critic_adam_scheduler", "parent_teacher", "unexpanded_initial", "updates")})
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.parent, args.output)
