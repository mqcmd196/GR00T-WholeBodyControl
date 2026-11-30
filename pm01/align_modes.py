"""Fit the human/VR encoder to the frozen PM01 robot encoder on paired training subjects."""

import argparse
import csv
import os
from pathlib import Path
import joblib
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F


def samples(row, item, args, g1, order, rng):
    from pm01.bones_retarget import load_csv
    from pm01.modalities import (
        human_recording,
        smpl_features,
        vr_features,
        vr_from_g1,
        orientations,
    )
    from pm01.direct_teacher_observations import root_trajectory_features

    n = len(item["dof"])
    if args.mode in ("vr", "headset"):
        gq = load_csv(args.bones / row["source"], [g1.joint(i).name for i in range(1, g1.njnt)])[0]
        bundle = vr_from_g1(gq, g1)
        if args.mode == "headset":
            from pm01.headset import recording

            causal = recording(gq, bundle)
        length = len(gq)
    else:
        local, body = human_recording(args.smpl_dir / (row["key"] + ".pkl"))
        length = len(local)
    if abs(n - length) > 2:
        raise ValueError(f"Misaligned {row['key']}: {n} PM01 / {length} input frames")
    q = item["dof"][:, order]
    dq = np.gradient(q, 0.02, axis=0)
    indices = rng.choice(min(n, length), min(args.frames, n, length), replace=False)
    f = np.minimum(indices[:, None] + np.arange(10) * 5, n - 1)
    quat = item["root_rot"]
    robot = Rotation.from_rotvec(rng.normal(0, 0.05, (len(indices), 3))) * orientations(
        quat[indices]
    )
    robot = robot.as_quat(scalar_first=True)
    root = (
        root_trajectory_features(
            torch.as_tensor(item["root_trans_offset"][f]), torch.as_tensor(quat[f])
        )
        .reshape(-1, 10, 9)
        .numpy()
    )
    cmd = np.concatenate([q[f].reshape(-1, 240), dq[f].reshape(-1, 240)], axis=1).reshape(
        -1, 10, 48
    )
    inverse = orientations(np.repeat(robot, 10, axis=0)).inv()
    ori = (inverse * orientations(quat[f].reshape(-1, 4))).as_matrix()[:, :, :2].reshape(-1, 10, 6)
    target = np.concatenate((cmd, ori, root), axis=2).reshape(len(indices), -1).astype("f")
    if args.mode == "headset":
        return torch.from_numpy(causal[indices]), torch.from_numpy(target)
    x = []
    for j, t in enumerate(indices):
        if args.mode == "smpl":
            fs = np.minimum(t + np.arange(10), length - 1)
            x.append(smpl_features(local[fs], body[fs], robot[j]))
        else:
            x.append(
                vr_features(
                    bundle["position"][t],
                    bundle["rotation"][t],
                    bundle["root_wxyz"][t],
                    robot[j],
                    bundle["lower_q"][t],
                    bundle["lower_dq"][t],
                )
            )
    return torch.tensor(np.stack(x), dtype=torch.float32), torch.from_numpy(target)


def fit(args):
    import mujoco
    import wandb
    from pm01.bones_retarget import G1_XML
    from pm01.paths import ASSETS, CONFIG, digest, read, write
    from pm01.modalities import ModeController, load_actor

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = __import__("omegaconf").OmegaConf.load(CONFIG / "training.yaml")
    native = read(ASSETS / "model.json")["joints_mujoco"]
    order = [native.index(n) for n in cfg.algo.config.actor.backbone.joint_names]
    data = joblib.load(args.library, mmap_mode="r")
    with (CONFIG / "motions.tsv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f, delimiter="\t")
            if r["split"] == "train" and r["source"].endswith(".csv") and r["key"] in data
        ]
    missing = []
    if args.mode == "smpl":
        missing = [r["key"] for r in rows if not (args.smpl_dir / (r["key"] + ".pkl")).is_file()]
        unavailable = set(missing)
        rows = [r for r in rows if r["key"] not in unavailable]
    if not rows:
        raise ValueError("No paired training motions in the library")
    indices = rng.permutation(len(rows))[: args.clips]
    selected = [rows[i] for i in indices]
    g = mujoco.MjModel.from_xml_path(str(G1_XML))
    actor = load_actor(args.policy).requires_grad_(False)
    policy = ModeController(actor, args.mode)
    if args.init_adapter:
        ck = torch.load(args.init_adapter, map_location="cpu", weights_only=True)
        if ck["controller"] != digest(args.policy) or ck["mode"] != args.mode or "context" in ck:
            raise ValueError(
                "Initial adapter must match the robot, input mode and latent-only architecture"
            )
        policy.load_adapter(ck)
    policy.to(args.device)
    optimizer = torch.optim.AdamW(policy.encoder.parameters(), lr=args.lr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sha = digest(args.policy)
    with wandb.init(
        project=args.project,
        group=os.environ.get("PM01_GROUP"),
        name="pm01-" + args.mode + "-alignment",
        dir=str(args.output.parent),
        mode="disabled" if args.no_wandb else "online",
    ) as run:
        features, targets = [], []
        sampled_frames = 0
        for i, row in enumerate(selected, 1):
            x, ref = samples(row, data[row["key"]], args, g, order, rng)
            with torch.no_grad():
                latents = actor.actor_module.encoders["g1"].module(ref.to(args.device))
            features.append(x)
            targets.append(latents.detach().cpu())
            sampled_frames += len(x)
            if i % 64 == 0 or i == len(selected):
                run.log(dict(sampled_clips=i, sampled_frames=sampled_frames))
        x, y = torch.cat(features).to(args.device), torch.cat(targets).to(args.device)
        for step in range(args.steps + 1):
            ix = torch.randint(len(y), (min(256, len(y)),), device=x.device)
            pred = policy.encoder(x[ix])
            loss = F.smooth_l1_loss(pred, y[ix])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite alignment")
            if step < args.steps:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    policy.encoder.parameters(), 1, error_if_nonfinite=True
                )
                optimizer.step()
            if step % 50 == 0:
                run.log(dict(update=step, latent_loss=float(loss.detach())))
        tmp = args.output.with_suffix(".tmp")
        torch.save(
            dict(controller=sha, mode=args.mode, encoder=policy.encoder.cpu().state_dict()), tmp
        )
        tmp.replace(args.output)
        write(
            args.output.with_suffix(".json"),
            dict(
                mode=args.mode,
                unavailable_source_keys=missing,
                initial_adapter=digest(args.init_adapter) if args.init_adapter else None,
                train_keys=[r["key"] for r in selected],
                frames=len(x),
                updates=args.steps,
                controller=sha,
                adapter=digest(args.output),
                wandb_url=run.url,
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--mode", choices=("smpl", "vr", "headset"), required=True)
    p.add_argument("--bones", type=Path)
    p.add_argument("--smpl-dir", type=Path)
    p.add_argument(
        "--init-adapter",
        type=Path,
        help="Optional existing encoder for the same controller and modality",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--clips", type=int, default=256)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if (a.mode == "smpl" and not a.smpl_dir) or (a.mode in ("vr", "headset") and not a.bones):
        p.error("Provide --smpl-dir for SMPL and --bones for virtual VR")
    if min(a.clips, a.steps, a.frames, a.threads) < 1:
        p.error("Training sizes must be positive")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    fit(a)


if __name__ == "__main__":
    main()
