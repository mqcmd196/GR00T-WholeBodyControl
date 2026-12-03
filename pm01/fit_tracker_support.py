"""Adapt a buffered tracker estimator with stance-foot and pelvis supervision on paired training clips."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import wandb

from pm01.headset_reference import load
from pm01.paths import digest, read, write


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(734)
    data = read(a.pairs / "manifest.json")
    n = data["frames"]
    arrays = {
        key: np.load(a.pairs / (key + ".npy"), mmap_mode="r")[:n] for key in ("x", "y", "support", "jacobian")
    }
    model = load(a.parent)
    base = load(a.parent)
    base.requires_grad_(False)
    support_head = nn.Linear(512, 2)
    optimizer = torch.optim.AdamW([*model.parameters(), *support_head.parameters()], lr=0.00012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.steps, eta_min=0.000012)
    low = torch.from_numpy(np.flatnonzero(arrays["y"][:, 56] < 0.65))
    if not len(low):
        raise ValueError("Paired targets include no low pelvis frames")
    scale = model.y_scale.view(10, 63)
    leg = [i for i, nm in enumerate(data["order"]) if nm.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))]
    if len(leg) != 12:
        raise ValueError("Expected 12 PM01 leg joints")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=a.project,
        name="PM01 support-supervised three trackers",
        dir=str(a.output.parent),
        mode="disabled" if a.no_wandb else "online",
        config={"steps": a.steps, "frames": n, "low_frames": len(low), "parent": digest(a.parent), "gpu_count": 0},
    ) as wb:
        for step in range(a.steps):
            ix = torch.cat([torch.randint(n, (224,)), low[torch.randint(len(low), (32,))]]).numpy()
            x, y, support, jac = [torch.from_numpy(arrays[k][ix]) for k in ("x", "y", "support", "jacobian")]
            hidden = model.net[:-1](((x - model.x_mean) / model.x_scale).clamp(-8, 8))
            pred = (model.net[-1](hidden) * model.y_scale + model.y_mean).reshape(-1, 10, 63)
            y = y.reshape_as(pred)
            err = pred - y
            normal = err / scale
            pose = F.smooth_l1_loss(normal, torch.zeros_like(normal))
            legs = F.smooth_l1_loss(normal[:, :5, leg], torch.zeros_like(normal[:, :5, leg]))
            root = F.smooth_l1_loss(normal[:, :5, 48:], torch.zeros_like(normal[:, :5, 48:]))
            offsets = (jac @ err[:, 0, :24, None][:, None]).squeeze(-1)
            offsets = offsets + F.pad(err[:, 0, 56, None], (2, 0))[:, None]
            feet = (
                F.smooth_l1_loss(offsets / 0.06, torch.zeros_like(offsets), reduction="none").mean(-1)
                * (1 + support.float())
            ).mean()
            contact = F.binary_cross_entropy_with_logits(support_head(hidden), support.float())
            with torch.no_grad():
                old = base(x).view_as(pred)
            preserve = F.smooth_l1_loss((pred - old) / scale, torch.zeros_like(pred))
            loss = pose + legs + 0.5 * root + 0.5 * feet + 0.2 * contact + 0.3 * preserve
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*model.parameters(), *support_head.parameters()], 1, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % 100 == 0:
                wb.log(
                    dict(
                        update=step,
                        loss=float(loss.detach()),
                        feet=float(feet.detach()),
                        contact=float(contact.detach()),
                        pose=float(pose.detach()),
                    )
                )
        tmp = a.output.with_suffix(".tmp")
        torch.save(
            dict(format="pm01-three-point-reference-v1", model=model.state_dict(), order=data["order"]), tmp
        )
        tmp.replace(a.output)
        write(
            a.output.with_suffix(".json"),
            dict(
                steps=a.steps,
                frames=n,
                clips=len(data["keys"]),
                subjects=len(data["subjects"]),
                parent_sha256=digest(a.parent),
                weights_sha256=digest(a.output),
                wandb=wb.url,
            ),
        )
        if not a.no_wandb:
            wb.save(str(a.output.resolve()), base_path=str(a.output.parent.resolve()), policy="now")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "parent", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    fit(p.parse_args())
