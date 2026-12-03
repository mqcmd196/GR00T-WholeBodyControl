"""Distill a simulated hop into the existing SONIC leg decoder, with action retention on training motions."""

import argparse
from collections import deque
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import torch
import wandb

from pm01.evaluate import SDKWalk, build_references, settings, simulate
from pm01.hop_teacher import JumpTeacher
from pm01.modalities import load_actor
from pm01.paths import digest, read, write
from pm01.sdk_training import save


class LegSamples:
    def __init__(self, actor, leg_ids):
        self.actor = actor
        self.legs = leg_ids
        self.layer = actor.actor_module.decoders["g1_dyn"].module[-1]
        if len(leg_ids) != 12 or not isinstance(self.layer, torch.nn.Linear) or self.layer.out_features != 24:
            raise ValueError("Expected 12 leg outputs on the 24-joint EDU decoder")
        self.hidden = []
        self.residual = []
        self.anchors = []

    def features(self, obs):
        hidden = []

        def capture(module, inputs):
            hidden.append(inputs[0].reshape(-1, self.layer.in_features))

        handle = self.layer.register_forward_pre_hook(capture)
        try:
            actions = self.actor(obs).reshape(-1, 24)
        finally:
            handle.remove()
        return hidden[0], actions

    def add(self, samples, actions):
        for i in range(0, len(samples), 128):
            batch = {k: torch.cat([r[k] for r in samples[i : i + 128]]) for k in ("actor_obs", "tokenizer")}
            hidden, base = self.features(batch)
            target = torch.as_tensor(np.asarray(actions[i : i + 128]), dtype=base.dtype)
            self.hidden.append(hidden)
            self.residual.append((target - base)[:, self.legs])

    def at(self, obs, ref, t, data, sdk):
        if t % 4:
            return self.actor(obs)
        h, out = self.features(obs)
        self.anchors.append(h)
        return out

    def fit(self, state, out):
        def matrix(rows):
            hidden = torch.cat(rows).double()
            return torch.cat([hidden, torch.ones((len(hidden), 1), dtype=hidden.dtype)], dim=1)

        x = matrix(self.hidden)
        anchors = matrix(self.anchors)
        labels = torch.cat(self.residual).double()
        gram = x.T @ x / len(x)
        lhs = gram + 0.75 * (anchors.T @ anchors) / len(anchors)
        lhs.diagonal().add_(0.001 * gram.diagonal().mean())
        coeff = torch.linalg.solve(lhs, x.T @ labels / len(x))
        metrics = dict(
            positive_frames=len(x),
            retention_frames=len(anchors),
            parent_action_mse=float(labels.square().mean()),
            fitted_action_mse=float((labels - x @ coeff).square().mean()),
            retained_action_rms=float((anchors @ coeff).square().mean().sqrt()),
        )
        if (
            not all(np.isfinite(list(metrics.values())))
            or metrics["fitted_action_mse"] >= metrics["parent_action_mse"]
        ):
            raise ValueError("Leg labels were not fitted")
        # Only change named rows; retain the reference actor and its packaged arm correction.
        actor = getattr(self.actor, "actor", self.actor) if "arm_tracking" in state else self.actor
        keys = {id(p): k for k, p in actor.named_parameters()}
        weights = dict(state["policy"])
        for p, delta in [(self.layer.weight, coeff[:-1].T), (self.layer.bias, coeff[-1])]:
            key = keys[id(p)]
            weights[key] = weights[key].clone()
            weights[key][self.legs] += delta.to(p)
        save(
            out,
            dict(policy=weights, **({"arm_tracking": state["arm_tracking"]} if "arm_tracking" in state else {})),
        )
        return metrics


def collect(teacher, reference, condition, band, student, share):
    samples = []
    actions = []
    previous = np.zeros(24)
    history = [deque(maxlen=10) for _ in range(5)]

    def training_action(sdk, state, t, label):
        nonlocal previous
        obs = sdk.observations(state, reference, min(t, len(reference["future"]) - 1), previous, history)
        samples.append(obs)
        actions.append(label.copy())
        if share:
            proposed = student(obs).reshape(-1).numpy().clip(-20, 20)
            previous = share * proposed + (1 - share) * label
        else:
            previous = label.copy()
        return previous

    result = teacher.rollout(band["parameters"], condition, band["feedback"], collect_action=training_action)
    if len(samples) != result["frames"]:
        raise ValueError("Action clock mismatch")
    return result, samples, actions


@torch.no_grad()
def train(args):
    torch.set_num_threads(2)
    cfg = settings()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = read(args.sources)
    if digest(args.policy) != spec["parent_sha256"]:
        raise ValueError("Unexpected initial controller")
    state = torch.load(args.policy, weights_only=True, mmap=True, map_location="cpu")
    teacher = JumpTeacher(args.policy)
    model = load_actor(args.policy)
    legs = [i for i, k in enumerate(teacher.sdk.names) if any(j in k for j in ("HIP_", "KNEE_", "ANKLE_"))]
    samples = LegSamples(model, legs)
    rows = read(args.library.with_name("manifest.json"))["clips"]
    options = sorted(
        r["key"]
        for r in rows
        if r["split"] == "train"
        and r["key"]
        .lower()
        .startswith(("walk", "crouch", "cellphone", "sitting", "pickup", "dance", "stand", "reach"))
    )
    keys = np.random.default_rng(81521).choice(options, 32, replace=False)
    lib = joblib.load(args.library, mmap_mode="r")
    data = {k: lib[k] for k in keys}
    bands = {b["delay_ms"]: b for b in spec["bands"]}
    if len(spec["bands"]) != 3 or set(bands) != {0, 20, 40}:
        raise ValueError("Supply a training reference for each supported delay")
    if args.fixed_source_delay is not None:
        source = bands[args.fixed_source_delay]
        bands = {ms: dict(source, delay_ms=ms) for ms in bands}
    run_bands = []
    for ms, b in bands.items():
        f = (args.sources.parent / b["reference"]).resolve()
        if digest(f) != b["sha256"] or b["split"] != "train":
            raise ValueError("Expected hash-checked training references")
        data["hop" + str(ms)] = joblib.load(f)
        run_bands.append(dict(b, reference=os.path.relpath(f, out)))
    write(out / "sources.json", dict(parent_sha256=spec["parent_sha256"], bands=run_bands))
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), data)
    for i, key in enumerate(keys):
        simulate(SDKWalk(cfg), cfg, samples, refs[key], i % 3)
    result = []
    files = {}
    write(
        out / "protocol.json",
        dict(
            source=digest(args.sources),
            parent=digest(args.policy),
            negative_keys=list(keys),
            stages=["teacher"] if args.expert_only else ["teacher", "mixed_student_states"],
            fixed_source_delay=args.fixed_source_delay,
            seed=args.seed,
        ),
    )
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group="pm01-command-recovery",
        dir=str(out),
        name="SONIC hop distillation on expert and learner states",
    ) as run:
        candidate = None
        for stage, share in enumerate((0.0,) if args.expert_only else (0.0, 0.55), 1):
            cases = []
            for i in range(args.starts):
                ms = (0, 20, 40)[i % 3]
                setting = ("sdk", "nominal")[i % 2]
                condition = (ms, setting, args.seed + stage * 1000 + i)
                r, x, y = collect(teacher, refs["hop" + str(ms)], condition, bands[ms], candidate, share)
                cases.append(r)
                if r["success"]:
                    samples.add(x, y)
            accepted = sum(r["success"] for r in cases)
            if accepted < 4:
                raise ValueError(f"Insufficient successful training starts at stage {stage}: {accepted}")
            path = out / f"stage-{stage}.pt"
            m = samples.fit(state, path)
            candidate = load_actor(path)
            result.append(dict(stage=stage, learner_fraction=share, conditions=cases, accepted=accepted, **m))
            files[path.name] = digest(path)
            write(out / "progress.json", dict(stages=result, files=files, wandb=run.url))
            run.log(dict(stage=stage, accepted=accepted, **m))
            run.save(str(path), base_path=str(out), policy="now")
        write(out / "complete.json", dict(stages=result, files=files, wandb=run.url))
        run.save(str(out / "complete.json"), base_path=str(out), policy="now")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("policy", "sources", "library", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seed", type=int, default=495160)
    p.add_argument("--starts", type=int, default=36)
    p.add_argument(
        "--expert-only", action="store_true", help="Use only the first fit on successful teacher states"
    )
    p.add_argument(
        "--fixed-source-delay",
        type=int,
        choices=(0, 20, 40),
        help="Train every delay against one demonstrated command",
    )
    args = p.parse_args()
    if args.starts < 6:
        p.error("At least six training starts are required")
    train(args)
