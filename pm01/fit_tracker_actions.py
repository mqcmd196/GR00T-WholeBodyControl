"""Distill robot-reference actions at states actually visited by the three-tracker policy."""

import argparse
import csv
import os
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
import torch
from torch.nn import functional as F


class CollectActions:
    def __init__(self, student, trackers, teacher_rollout, samples):
        self.student = student
        self.trackers = trackers
        self.teacher_rollout = teacher_rollout
        self.samples = samples

    def at(self, obs, ref, t, data, sdk):
        features = torch.from_numpy(self.trackers[t])[None]
        prop = obs["actor_obs"].reshape(1, 780)
        if self.teacher_rollout or t % 3 == 0:
            label = self.student.actor(obs)
        if t % 3 == 0:
            self.samples.append((features, prop, label.reshape(1, 24)))
        if self.teacher_rollout:
            return label
        return self.student(features, prop)


def train(args):
    from omegaconf import OmegaConf
    import wandb

    from pm01.bones_retarget import G1_XML, load_csv
    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.headset import recording
    from pm01.modalities import ModeController, load_actor, vr_from_g1
    from pm01.paths import CONFIG, SDK, digest, write

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sha = digest(args.policy)
    ck = torch.load(args.adapter, weights_only=True, map_location="cpu")
    if ck["controller"] != sha or ck["mode"] != "headset":
        raise ValueError("Tracker adapter belongs to a different robot controller")
    actor = load_actor(args.policy)
    student = ModeController(actor, "headset").eval()
    student.load_adapter(ck)
    if args.robot_context and student.context is None:
        student.enable_proprioception()
    cfg = settings()
    sdk = SDKWalk(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    data = joblib.load(args.library, mmap_mode="r")
    with (CONFIG / "motions.tsv").open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream, delimiter="\t")
            if r["split"] == "train" and r["key"] in data and r["source"].endswith(".csv")
        ]
    if not rows:
        raise ValueError("No paired training clips")
    chosen = rng.permutation(len(rows))[: args.clips]
    rows = [rows[i] for i in chosen]
    g1 = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [g1.joint(i).name for i in range(1, g1.njnt)]
    examples = []
    rollouts = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=args.project,
        group=os.getenv("PM01_GROUP"),
        name="headset-sdk-action-distillation",
        dir=str(args.output.parent),
        mode="disabled" if args.no_wandb else "online",
    ) as run:
        with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
            for i, row in enumerate(rows):
                key = row["key"]
                item = data[key]
                q = load_csv(args.bones / row["source"], names)[0]
                if abs(len(q) - len(item["dof"])) > 2 or item["fps"] != 50:
                    raise ValueError("Unpaired 50 Hz motion: " + key)
                n = min(len(q), len(item["dof"]))
                length = min(500, n)
                start = rng.integers(n - length + 1)
                window = {
                    k: v[start : start + length].copy()
                    if isinstance(v, np.ndarray) and v.ndim and len(v) == len(item["dof"])
                    else v
                    for k, v in item.items()
                }
                ref = build_references(cfg, Path(folder), {key: window})[key]
                q = q[start : start + length]
                packets = recording(q, vr_from_g1(q, g1))
                for j, expert in enumerate((False, True)):
                    ticks = (i + j) % 3
                    sdk.kd = nominal if (i + j) % 2 == 0 else nominal.clip(*clamp)
                    size = len(examples)
                    result = simulate(
                        sdk, cfg, CollectActions(student, packets, expert, examples), ref, ticks
                    )
                    rollouts.append(
                        dict(
                            key=key,
                            subject=row["subject"],
                            start=int(start),
                            teacher=expert,
                            delay_ms=ticks * 20,
                            completed=result["completed"],
                            seconds=result["survival_s"],
                            samples=len(examples) - size,
                        )
                    )
                if (i + 1) % 8 == 0:
                    run.log(dict(clips=i + 1, samples=len(examples)))
        x, prop, action = [torch.cat(c).to(args.device) for c in zip(*examples, strict=True)]
        student.to(args.device)
        trained = student.context if student.context is not None else student.encoder
        opt = torch.optim.AdamW(trained.parameters(), lr=args.lr)
        for update in range(args.steps):
            idx = torch.randint(len(x), (min(128, len(x)),), device=x.device)
            predicted = student(x[idx], prop[idx])
            loss = F.smooth_l1_loss(predicted, action[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite imitation loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if (update + 1) % 50 == 0:
                run.log(dict(update=update + 1, action_loss=float(loss.detach())))
        tmp = args.output.with_suffix(".tmp")
        payload = dict(controller=sha, mode="headset", encoder=student.encoder.cpu().state_dict())
        if student.context is not None:
            payload["context"] = student.context.cpu().state_dict()
        torch.save(payload, tmp)
        tmp.replace(args.output)
        write(
            args.output.with_suffix(".json"),
            dict(
                controller=sha,
                adapter=digest(args.output),
                parent=digest(args.adapter),
                uses_robot_context=student.context is not None,
                steps=args.steps,
                frames=len(x),
                rollouts=rollouts,
                wandb=run.url,
            ),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "adapter", "library", "bones", "policy", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sdk", type=Path)
    p.add_argument(
        "--robot-context",
        action="store_true",
        help="Keep the tracker encoder fixed and learn a correction using measured robot state",
    )
    p.add_argument("--clips", type=int, default=96)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=30417)
    p.add_argument("--lr", type=float, default=0.00008)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    args = p.parse_args()
    if min(args.clips, args.steps) < 1 or args.lr <= 0:
        p.error("Positive training sizes and rate required")
    os.environ["PM01_WORK"] = str(args.work.resolve())
    if args.sdk:
        os.environ["PM01_SDK"] = str(args.sdk.resolve())
    train(args)


if __name__ == "__main__":
    main()
