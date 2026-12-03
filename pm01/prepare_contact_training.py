"""Prepare a retained SONIC update with measured jump clearances and floor recovery references."""

import argparse
import itertools
from pathlib import Path
import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.contact_reward import lower_sole
from pm01.evaluate import SDKWalk, settings
from pm01.paths import digest, read, write


def prepare(a):
    src = a.source.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "contact.json").exists():
        raise ValueError("Use a fresh output directory")
    for name in ("assets", "sources"):
        (out / name).symlink_to((src / name).resolve(), target_is_directory=True)
    (out / "data").mkdir()
    (out / "finetune").mkdir()
    (out / "distill").mkdir()
    for file in ["data/train.pkl", "distill/last.pt"]:
        (out / file).symlink_to((src / file).resolve(strict=True))
    manifest = read(src / "data/manifest.json")
    lib = joblib.load(src / "data/train.pkl", mmap_mode="r")
    sdk = SDKWalk(settings())
    m = sdk.m
    d = mujoco.MjData(m)
    feet = [m.body("LINK_ANKLE_ROLL_" + side).id for side in "LR"]
    footgeom = [
        [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body("LINK_FOOT_" + side).id and m.geom_group[g] == 3]
        for side in "LR"
    ]
    mujoco.mj_kinematics(m, d)
    corners = []
    for body, geoms in zip(feet, footgeom):
        points = []
        for g in geoms:
            assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
            local = np.array(list(itertools.product([-1, 1], repeat=3))) * m.geom_size[g]
            world = local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            points.extend((world - d.xpos[body]) @ d.xmat[body].reshape(3, 3))
        corners.append(points)
    cloud = torch.tensor(np.asarray(corners))
    native = read(src / "assets/model.json")["joints_mujoco"]
    order = [m.jnt_qposadr[m.joint(k).id] for k in native]
    family = {}
    facts = {}
    for key in lib:
        lower = key.lower()
        if not any(s in lower for s in ("jump", "hop", "fallandgetup", "ground1", "ground2")):
            continue
        item = lib[key]
        pos = []
        quat = []
        exact = []
        for r, q, j in zip(item["root_trans_offset"], item["root_rot"], item["dof"], strict=True):
            d.qpos[:3] = r
            d.qpos[3:7] = q
            d.qpos[order] = j
            mujoco.mj_kinematics(m, d)
            pos.append(d.xpos[feet].copy())
            quat.append(d.xquat[feet].copy())
            ids = np.array(footgeom).ravel()
            exact.append((d.geom_xpos[ids, 2] - (abs(d.geom_xmat[ids, 6:9]) * m.geom_size[ids]).sum(-1)).min())
        height = lower_sole(torch.tensor(np.asarray(pos)), torch.tensor(np.asarray(quat)), cloud).numpy()
        np.testing.assert_allclose(height, exact, atol=1e-7)
        flight = int((height > 0.015).sum())
        z = item["root_trans_offset"][:, 2]
        is_floor = z.min() < 0.45 and (z[-25:] > 0.65).all()
        if ("jump" in lower or "hop" in lower) and flight >= 3 and height.max() >= 0.035:
            family[key] = 1
        if is_floor and ("getup" in lower or "ground" in lower):
            family[key] = 2
        facts[key] = dict(
            max_sole=float(height.max()),
            airborne_frames=flight,
            minimum_root=float(z.min()),
            end_height=float(z[-1]),
            family=family.get(key, 0),
        )
    train = [r for r in manifest["clips"] if r["split"] == "train"]
    assert set(lib) == {r["key"] for r in train} and set(family.values()) == {1, 2}
    mass = [1 - a.hop_mass - a.floor_mass, a.hop_mass, a.floor_mass]
    if min(mass) <= 0:
        raise ValueError("Invalid sampling fractions")
    sums = [sum(r["weight"] for r in train if family.get(r["key"], 0) == i) for i in range(3)]
    for r in train:
        i = family.get(r["key"], 0)
        r["weight"] *= mass[i] / sums[i]
    write(out / "data/manifest.json", manifest)
    cfg = OmegaConf.load(src / "finetune/base.yaml")
    cfg.seed = 20261203
    cfg.num_envs = 1024
    cfg.algo.config.num_learning_iterations = a.steps
    cfg.manager_env.rewards.tracking_body_pos.func = "pm01.contact_reward:contact_tracking"
    for k in ("actor_learning_rate", "adaptive_lr_min", "adaptive_lr_max"):
        setattr(cfg.algo.config, k, a.lr)
    OmegaConf.save(cfg, out / "finetune/train.yaml")
    write(out / "daily.json", dict(retention_weight=0.20, new_activities=sorted(family)))
    write(
        out / "contact.json",
        dict(
            family=family,
            sole_corners=cloud.tolist(),
            measurements=facts,
            prior_sha256=digest(src / "distill/last.pt"),
            manifests=[digest(src / "data/manifest.json"), digest(out / "data/manifest.json")],
            sampling_mass=mass,
            steps=a.steps,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--hop-mass", type=float, default=0.23)
    p.add_argument("--floor-mass", type=float, default=0.17)
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--lr", type=float, default=3e-6)
    prepare(p.parse_args())
