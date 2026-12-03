"""Refine a 60 ms tracker encoder with PM01 foot and hand position supervision."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from pm01.headset_reference import load
from pm01.paths import ASSETS, digest, read, write

LINKS = ("LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R", "LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R")
# Points on the sole and at the end of the arm, in each terminal link's coordinates.
OFFSETS = np.array([[0.04, 0, -0.045], [0.04, 0, -0.045], [0, 0, -0.12], [0, 0, -0.12]])


class TrackerKinematics(nn.Module):
    def __init__(self, model, joint_order):
        super().__init__()
        paths = []
        for link in LINKS:
            body = model.body(link).id
            chain = []
            while body != model.body("LINK_BASE").id:
                if body == 0 or model.body_jntnum[body] != 1:
                    raise ValueError("Expected articulated EDU limb under LINK_BASE")
                j = model.body_jntadr[body]
                if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or np.any(model.jnt_pos[j]):
                    raise ValueError("Expected one hinge at the link origin")
                chain.append(
                    (
                        joint_order.index(model.joint(j).name),
                        model.body_pos[body],
                        model.body_quat[body],
                        model.jnt_axis[j],
                    )
                )
                body = model.body_parentid[body]
            paths.append(chain[::-1])
        if len({len(path) for path in paths}) != 1:
            raise ValueError("Expected six joints in each PM01 chain, including the waist for arms")
        self.depth = len(paths[0])
        indices, positions, rotations, axes = zip(*(row for chain in paths for row in chain), strict=True)
        self.register_buffer("indices", torch.tensor(indices).reshape(4, -1))
        self.register_buffer("offsets", torch.tensor(OFFSETS, dtype=torch.float))
        self.register_buffer("pos", torch.tensor(np.array(positions), dtype=torch.float).reshape(4, -1, 3))
        self.register_buffer(
            "rotation",
            torch.tensor(
                Rotation.from_quat(np.array(rotations), scalar_first=True).as_matrix(), dtype=torch.float
            ).reshape(4, -1, 3, 3),
        )
        x, y, z = np.asarray(axes).T
        zero = np.zeros_like(x)
        skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(4, -1, 3, 3)
        self.register_buffer("skew", torch.tensor(skew, dtype=torch.float))
        self.register_buffer("square", self.skew @ self.skew)
        self.register_buffer("identity", torch.eye(3))

    def forward(self, q):
        joint = q[..., self.indices, None, None]
        local = self.rotation @ (self.identity + joint.sin() * self.skew + (1 - joint.cos()) * self.square)
        points = self.offsets.unsqueeze(-1)
        # Evaluate all four paths at once, from the end of each limb to the pelvis.
        for depth in reversed(range(self.depth)):
            points = local[..., depth, :, :] @ points + self.pos[:, depth, :, None]
        return points.squeeze(-1)


def fit(args):
    import wandb

    torch.manual_seed(19245)
    dev = torch.device(args.device)
    if args.steps < 2 or (dev.type == "cuda" and torch.cuda.device_count() != 1):
        raise ValueError("Use a finite fit with one selected GPU or CPU")
    meta = read(args.cache / "complete.json")
    pairs = read(args.pairs / "manifest.json")
    if (
        meta["preview"] != 3
        or meta["pairs"] != digest(args.pairs / "manifest.json")
        or meta["labels"] != digest(args.pairs / "y.npy")
        or meta["inputs"] != digest(args.cache / "inputs.npy")
    ):
        raise ValueError("Training examples do not match the paired labels")
    x = torch.from_numpy(np.load(args.cache / "inputs.npy")).to(dev)
    target = torch.from_numpy(np.load(args.pairs / "y.npy")).to(dev)
    if (len(x), len(target)) != (meta["frames"], meta["frames"]):
        raise ValueError("Training row count mismatch")
    order = pairs["order"]
    fk = TrackerKinematics(mujoco.MjModel.from_xml_path(str(ASSETS / "pm01_edu.xml")), order).to(dev)
    model = load(args.parent).to(dev).train()
    model.forecast.requires_grad_(False)
    teacher_scale = model.parent.y_scale
    optimizer = torch.optim.AdamW(model.parent.parameters(), lr=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=8e-6)
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ([31, 32, 33, *range(37, 43)], [34, 35, 36, *range(43, 49)])
    horizon = [0, 2, 5, 9]
    source = digest(args.parent)
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group="pm01-command-recovery",
        dir=str(args.output),
        name=f"Physical endpoint fit, {5 if model.ankles else 3} trackers",
        config=dict(source=source, steps=args.steps, inputs=meta),
    ) as wb:
        for step in range(1, args.steps + 1):
            ids = torch.randint(len(x), (256,), device=dev)
            obs = x[ids]
            if model.ankles:
                ticks = torch.arange(10, device=dev)
                for cols in fields:
                    start = torch.randint(-6, 10, (len(ids), 1), device=dev)
                    mask = (torch.rand(len(ids), 1, device=dev) < 0.35) & (ticks >= start) & (ticks < start + 7)
                    obs[:, :, cols] = obs[:, :, cols].masked_fill(mask[:, :, None], 0)
            else:
                obs = obs[:, :, :31]
            pred = model(obs.reshape(len(ids), -1))
            truth = target[ids]
            encoder_loss = F.smooth_l1_loss((pred - truth) / teacher_scale, torch.zeros_like(pred))
            actual = fk(pred.view(-1, 10, 63)[:, horizon, :24])
            expected = fk(truth.view(-1, 10, 63)[:, horizon, :24])
            endpoint_loss = F.smooth_l1_loss((actual - expected) / 0.035, torch.zeros_like(actual))
            loss = encoder_loss + endpoint_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parent.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if step % 100 == 0:
                wb.log(dict(update=step, encoder=encoder_loss.item(), endpoint=endpoint_loss.item()))
            if step in (args.steps // 2, args.steps):
                dest = args.output / f"step-{step}.pt"
                temp = dest.with_suffix(".tmp")
                torch.save(
                    dict(
                        format="pm01-tracker-forecast-v1",
                        order=order,
                        ankles=model.ankles,
                        model=model.parent.state_dict(),
                        forecast=model.forecast.state_dict(),
                    ),
                    temp,
                )
                temp.replace(dest)
                wb.save(str(dest), base_path=str(args.output), policy="now")
        write(
            args.output / "complete.json",
            dict(
                wandb=wb.url,
                source=source,
                steps=args.steps,
                files={f.name: digest(f) for f in args.output.glob("*.pt")},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pairs", "cache", "parent", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--steps", type=int, default=4000)
    fit(p.parse_args())
