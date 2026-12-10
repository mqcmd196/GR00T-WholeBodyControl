"""Add signed regional load feedback to the collision-clearance floor teacher."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf
import torch

from pm01.floor_contact_state import GROUPS
from pm01.paths import digest, read, write
from pm01.prepare_pelvis_teacher import FIRST


def add_contact_inputs(payload):
    policy = payload["policy"]
    weight = policy[FIRST]
    marker = "actor_module.contact_load_version"
    if (payload["updates"] != 0 or weight.shape[1] != 1412 or marker in policy
            or policy["actor_module.pelvis_state_version"].item() != 1
            or policy["actor_module.twist_heading_version"].item() != 1):
        raise ValueError("Expected the initialized teacher with two measured pelvis features")
    slots = [s for s in payload["optimizer"]["state"].values()
             if "exp_avg" in s and s["exp_avg"].shape == weight.shape]
    if len(slots) != 1:
        raise ValueError("Could not identify the teacher input layer in Adam")

    def insert(t):
        if t.shape != weight.shape:
            raise ValueError("Unexpected teacher moment shape")
        return torch.cat([t[:, :-2], t.new_zeros((len(t), len(GROUPS))), t[:, -2:]], dim=1)

    policy[FIRST] = insert(weight)
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key in slots[0]:
            slots[0][key] = insert(slots[0][key])
    policy[marker] = torch.tensor(1)


def prepare(parent, output):
    parent, output = parent.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    initial = parent / "teacher/initial.pt"
    old = read(parent / "decision.json")
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    backbone = cfg.algo.config.actor.backbone
    if (cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.FloorClearanceCallback"
            or old["source_actor_critic_adam_scheduler"] != digest(initial) or not backbone.measured_pelvis):
        raise ValueError("Expected the unmodified clearance teacher at its recorded initialization")
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.FloorContactStateCallback"
    backbone.contact_loads = True
    cfg.manager_env.observations.tokenizer.measured_contact_loads = {
        "_target_": "isaaclab.managers.ObservationTermCfg", "func": "pm01.floor_contact_state:measured_contact_loads"}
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
        payload = torch.load(initial, weights_only=True, mmap=True, map_location="cpu")
        add_contact_inputs(payload)
        target = stage / "teacher/initial.pt"
        torch.save(payload, target)
        shutil.copyfile(target, stage / "teacher/last.pt")
        OmegaConf.save(cfg, stage / "teacher/train.yaml", resolve=False)
        write(stage / "decision.json", dict(source_actor_critic_adam_scheduler=digest(target),
              parent_teacher=old["parent_teacher"], unexpanded_initial=digest(initial), updates=old["updates"]))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.parent, args.output)
