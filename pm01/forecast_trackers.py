"""Reconstruct a released tracker's two missing future samples from a 60 ms input buffer."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pm01.headset import HISTORY
from pm01.headset_reference import ReferenceFit
from pm01.paths import digest, read, write


class SensorForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(49))
        self.register_buffer("scale", torch.ones(49))
        self.net = nn.Sequential(
            nn.Linear(490, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 490)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        # HISTORY+3 and HISTORY+9 overlap at eight timestamps, spaced three ticks apart.
        x = features.reshape(-1, 10, 49)
        present_l = x[..., 37:43].abs().sum(-1, keepdim=True) > 0
        present_r = x[..., 43:49].abs().sum(-1, keepdim=True) > 0
        valid = torch.cat(
            (
                torch.ones_like(x[..., :31], dtype=torch.bool),
                present_l.expand(-1, -1, 3),
                present_r.expand(-1, -1, 3),
                present_l.expand(-1, -1, 6),
                present_r.expand(-1, -1, 6),
            ),
            dim=-1,
        )
        z = torch.where(valid, (x - self.mean) / self.scale, 0).clamp(-10, 10)
        # Start from the latest measurement available for each channel; correct only missing samples.
        offsets = torch.arange(10, device=x.device).view(1, 10, 1)
        index = torch.where(valid, offsets, -1).cummax(dim=1).values
        observed = z.gather(1, index.clamp_min(0))
        guess = torch.cat((observed[:, 2:], observed[:, -1:].expand(-1, 2, -1)), dim=1)
        pred = (guess + self.net(z.flatten(1)).view_as(guess)) * self.scale + self.mean
        overlap = torch.where(valid[:, 2:], x[:, 2:], pred[:, :8])
        return torch.cat((overlap, pred[:, 8:]), dim=1)


class ForecastReference(nn.Module):
    command = staticmethod(ReferenceFit.command)

    def __init__(self, parent, forecast):
        super().__init__()
        self.parent = parent
        self.forecast = forecast
        self.ankles = parent.ankles
        self.offsets = HISTORY + 3

    def forward(self, x):
        sensors = x.reshape(-1, 10, 49 if self.ankles else 31)
        if not self.ankles:
            sensors = F.pad(sensors, (0, 18))
        pred = self.forecast(sensors)
        return self.parent(pred[..., : 49 if self.ankles else 31].flatten(1))


def fit(a):
    import wandb

    from pm01.headset_reference import load

    torch.manual_seed(12801)
    torch.set_num_threads(2)
    device = torch.device(a.device)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Select one GPU for this fit")
    if a.steps < 2:
        raise ValueError("At least two updates are required")
    manifests = [read(p / "complete.json") for p in (a.short, a.full)]
    if [m["preview"] for m in manifests] != [3, 9] or any(
        manifests[0][k] != manifests[1][k] for k in ("pairs", "frames", "labels")
    ):
        raise ValueError("The short and full features must refer to identical training frames")
    arrays = []
    for directory, m in zip((a.short, a.full), manifests, strict=True):
        path = directory / "inputs.npy"
        if digest(path) != m["inputs"]:
            raise ValueError("Changed training features")
        arrays.append(torch.from_numpy(np.load(path)).to(device))
    x, y = arrays
    if not torch.equal(x[:, 2:], y[:, :8]):
        raise ValueError("Overlapping tracker samples do not match")
    teachers = [load(a.three).to(device).requires_grad_(False), load(a.five).to(device).requires_grad_(False)]
    forecaster = SensorForecast().to(device)
    forecaster.mean.copy_(y.mean((0, 1)))
    forecaster.scale.copy_(y.std((0, 1)).clamp_min(0.025))
    optimizer = torch.optim.AdamW(forecaster.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.steps, eta_min=5e-5)
    a.out.mkdir(parents=True, exist_ok=True)
    args = dict(short=manifests[0], full=manifests[1], parents=[digest(a.three), digest(a.five)], updates=a.steps)
    order = torch.load(a.three, map_location="cpu", weights_only=True)["order"]
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group="pm01-command-recovery",
        dir=str(a.out),
        name="Forecast missing tracker frames before fixed 3- and 5-point encoders",
        config=args,
    ) as run:
        for step in range(1, a.steps + 1):
            ankle = bool(step % 2)
            idx = torch.randint(len(x), (384,), device=device)
            obs = x[idx]
            target = y[idx]
            if ankle:
                for cols in ([31, 32, 33, *range(37, 43)], [34, 35, 36, *range(43, 49)]):
                    start = torch.randint(-6, 10, (len(idx), 1), device=device)
                    tick = torch.arange(10, device=device)
                    mask = (torch.rand((len(idx), 1), device=device) < 0.35) & (tick >= start) & (tick < start + 7)
                    obs[:, :, cols] = obs[:, :, cols].masked_fill(mask[:, :, None], 0)
            else:
                obs[:, :, 31:] = 0
            predicted = forecaster(obs)
            width = 49 if ankle else 31
            loss = F.smooth_l1_loss(
                predicted[:, -2:, :width] / forecaster.scale[:width],
                target[:, -2:, :width] / forecaster.scale[:width],
            )
            if ankle:
                loss += F.smooth_l1_loss(
                    predicted[:, :8, 31:] / forecaster.scale[31:], target[:, :8, 31:] / forecaster.scale[31:]
                )
            teacher = teachers[int(ankle)]
            goal = teacher(target[:, :, :width].flatten(1))
            decoded = teacher(predicted[:, :, :width].flatten(1))
            decoder_loss = F.smooth_l1_loss(decoded / teacher.y_scale, goal / teacher.y_scale)
            loss += decoder_loss * 2
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(forecaster.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if step % 100 == 0:
                run.log(dict(update=step, loss=loss.item(), decoder_loss=decoder_loss.item()))
            if step in (a.steps // 2, a.steps):
                for name, model in zip(("three", "five"), teachers, strict=True):
                    f = a.out / f"{name}-{step}.pt"
                    state = dict(
                        format="pm01-tracker-forecast-v1",
                        order=order,
                        ankles=model.ankles,
                        model=model.state_dict(),
                        forecast=forecaster.state_dict(),
                    )
                    torch.save(state, f.with_suffix(".tmp"))
                    f.with_suffix(".tmp").replace(f)
                    run.save(str(f), base_path=str(a.out), policy="now")
        write(
            a.out / "complete.json",
            dict(**args, wandb=run.url, files={f.name: digest(f) for f in a.out.glob("*.pt")}),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("short", "full", "three", "five", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], required=True)
    parser.add_argument("--steps", type=int, default=10000)
    fit(parser.parse_args())
