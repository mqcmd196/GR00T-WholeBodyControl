"""Build a matched floor teacher and its 50 Hz reference center-of-mass velocity table."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from omegaconf import OmegaConf

from pm01.floor_com_lift import reference_com_height
from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


def table(panel, target, assets):
    model = MotionAudit(assets).model
    rows = read(panel)["motions"]
    keys = [r["key"] for r in rows]
    if not keys or len(set(keys)) != len(rows):
        raise ValueError("Expected distinct floor training keys")
    lengths = np.asarray([r["frames"][1] - r["frames"][0] for r in rows])
    speeds = np.zeros((len(rows), max(lengths)), np.float32)
    low = np.zeros(speeds.shape, dtype=bool)
    for i, row in enumerate(rows):
        if row["split"] != "train" or row["family"] != "floor" or digest(row["path"]) != row["sha256"]:
            raise ValueError(f"Invalid training reference {keys[i]}")
        item = joblib.load(row["path"])
        if item["fps"] != 50 or len(item["root_rot"]) != lengths[i] or lengths[i] < 3:
            raise ValueError("Expected a 50 Hz floor recording")
        qpos = np.concatenate([item[k] for k in ("root_trans_offset", "root_rot", "dof")], axis=1)
        h = reference_com_height(model, qpos)
        speeds[i, :len(h)] = np.gradient(h, 1 / 50)
        low[i, :len(h)] = qpos[:, 2] < .55
    if not (low & (speeds > .1)).any():
        raise ValueError("Missing low rising reference frames")
    np.savez_compressed(target, keys=keys, lengths=lengths, com_vz=speeds, low=low)


def prepare(parent, output):
    if output.exists():
        raise FileExistsError(output)
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    cb = cfg.callbacks.checkpoint
    if cb._target_ != "pm01.retained_ppo.FadingPelvisSupportCallback" or "floor_com_lift" in cfg.manager_env.rewards:
        raise ValueError("Expected an unchanged floor exercise teacher")
    cb._target_ = "pm01.retained_ppo.FloorLiftCallback"
    cfg.manager_env.rewards.floor_com_lift = dict(_target_="isaaclab.managers.RewardTermCfg",
                                                    func="pm01.floor_com_lift:upward_com_tracking",
                                                    weight=1.0, params=dict(command_name="motion"))
    original = read(parent / "decision.json")
    initial = parent / "teacher/initial.pt"
    if digest(initial) != original["source_actor_critic_adam_scheduler"]:
        raise ValueError("Unexpected initialization")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "trial"
        (work / "teacher").mkdir(parents=True)
        for n in ("assets", "sources"):
            (work / n).symlink_to((parent / n).resolve(strict=True), target_is_directory=True)
        shutil.copytree(parent / "data", work / "data")
        for n in ("floor_resets.json", "daily.json", "contact.json", "floor-support.npz",
                  "floor-support.json", "exercise-panel.json", "lying-training-panel.json"):
            shutil.copyfile(parent / n, work / n)
        table(work / "lying-training-panel.json", work / "floor-com.npz", work / "assets")
        for n in ("initial.pt", "last.pt"):
            shutil.copyfile(initial, work / "teacher" / n)
        OmegaConf.save(cfg, work / "teacher/train.yaml", resolve=False)
        write(work / "decision.json", {k:original[k] for k in ("source_actor_critic_adam_scheduler", "parent_teacher",
                                                               "unexpanded_initial", "updates")})
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    prepare(a.parent, a.output)
