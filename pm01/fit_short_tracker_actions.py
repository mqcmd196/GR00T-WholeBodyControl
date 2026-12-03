"""Match the actions of frozen SONIC on physical SDK states visited by a short-buffer tracker."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pm01.headset_reference import load
from pm01.modalities import load_actor
from pm01.paths import digest, read, write
from pm01.tracker_endpoint_fit import tracking_token


def fit(a):
    import wandb

    torch.set_num_threads(2)
    torch.manual_seed(19752)
    device = torch.device(a.device)
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expected a single selected GPU")
    info = read(a.states / "complete.json")
    adapter = load(a.adapter).to(device).train()
    count = 5 if adapter.ankles else 3
    source = digest(a.adapter)
    if info["five" if adapter.ankles else "three"] != source or info["policy"] != digest(a.policy):
        raise ValueError("Action labels must come from the matched short-buffer adapter and controller")
    cache = read(a.cache / "complete.json")
    if (
        cache["pairs"] != info["pairs"]
        or cache["preview"] != 3
        or cache["inputs"] != digest(a.cache / "inputs.npy")
    ):
        raise ValueError("Wrong corpus for sensor-adapter retention")
    ordinary = (
        torch.from_numpy(np.load(a.cache / "inputs.npy"))
        .to(device)[:, :, : 49 if adapter.ankles else 31]
        .flatten(1)
    )
    previous = load(a.adapter).to(device).eval().requires_grad_(False)
    actor = load_actor(a.policy).to(device).eval().requires_grad_(False)
    adapter.forecast.requires_grad_(False)
    fields = ("sensors", "proprio", "rotation", "exact_action", "tracker_action")
    arrays = {k: [] for k in fields}
    for r in info["rows"]:
        if str(count) not in r:
            continue
        record = r[str(count)]
        file = a.states / record["file"]
        if digest(file) != record["sha256"]:
            raise ValueError("Changed physical training states")
        with np.load(file, allow_pickle=False) as batch:
            if set(batch.files) != set(fields) or any(len(batch[k]) != record["frames"] for k in fields):
                raise ValueError("Incomplete state samples")
            for k in fields:
                arrays[k].append(batch[k])
    batch = {k: torch.from_numpy(np.concatenate(v)).to(device) for k, v in arrays.items()}
    n = len(batch["sensors"])
    if n != info["frames"][str(count)] or n < 100:
        raise ValueError("Insufficient training states")

    def command(indices):
        ref = adapter(batch["sensors"][indices])
        token = tracking_token(ref, batch["rotation"][indices])
        return actor(dict(tokenizer=token.unsqueeze(1), actor_obs=batch["proprio"][indices, None])).reshape(-1, 24)

    # Confirm batched training uses the same heading, joint order, history and action scale as SDK replay.
    with torch.no_grad():
        indices = torch.linspace(0, n - 1, 32, device=device).long()
        saved = batch["tracker_action"][indices]
        initial = command(indices)
        difference = initial - saved
        mismatch = float(difference.square().mean().sqrt())
        if not np.isfinite(mismatch) or mismatch > 0.04:
            raise ValueError(f"SDK action mismatch before fit: {mismatch:.5f}")
    a.out.mkdir(parents=True, exist_ok=False)
    opt = torch.optim.AdamW(adapter.parent.parameters(), lr=2.0e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=4.0e-6)
    spec = dict(
        states=digest(a.states / "complete.json"),
        base=source,
        controller=info["policy"],
        count=count,
        steps=a.steps,
        training_frames=n,
        initial_batched_sdk_action_rmse=mismatch,
        initial_max_abs_difference=float(difference.abs().max()),
    )
    write(a.out / "protocol.json", spec)
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group="pm01-command-recovery",
        name=f"Physical action supervision for {count} trackers",
        dir=str(a.out),
        config=spec,
    ) as wb:
        files = {}
        for step in range(1, a.steps + 1):
            ii = torch.randint(n, (192,), device=device)
            jj = torch.randint(len(ordinary), (192,), device=device)
            action_loss = F.smooth_l1_loss(command(ii), batch["exact_action"][ii], beta=0.25)
            pred = adapter(ordinary[jj])
            with torch.no_grad():
                anchor = previous(ordinary[jj])
            retain = F.smooth_l1_loss((pred - anchor) / adapter.parent.y_scale, torch.zeros_like(pred), beta=0.1)
            loss = action_loss + retain
            opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(adapter.parent.parameters(), 1.0, error_if_nonfinite=True)
            if step == 1 and norm.item() == 0:
                raise ValueError("No action gradient reached the tracker adapter")
            opt.step()
            sched.step()
            if step % 50 == 0:
                wb.log(
                    dict(
                        update=step,
                        same_state_action_loss=action_loss.item(),
                        corpus_retention=retain.item(),
                        parent_action_loss=F.smooth_l1_loss(
                            batch["tracker_action"][ii], batch["exact_action"][ii], beta=0.25
                        ).item(),
                    )
                )
            if step in (a.steps // 2, a.steps):
                f = a.out / f"step-{step}.pt"
                tmp = f.with_suffix(".tmp")
                initial_state = torch.load(a.adapter, weights_only=True, map_location="cpu", mmap=True)
                torch.save({**initial_state, "model": adapter.parent.state_dict()}, tmp)
                tmp.replace(f)
                files[f.name] = digest(f)
                wb.save(str(f), base_path=str(a.out), policy="now")
        write(a.out / "complete.json", dict(**spec, files=files, wandb=wb.url))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("states", "cache", "adapter", "policy", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    if a.steps < 2:
        p.error("Require at least two updates")
    fit(a)
