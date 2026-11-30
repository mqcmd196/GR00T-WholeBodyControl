"""Fit SONIC leg actions to a native 50 Hz teacher, then evaluate SONIC without the teacher."""

import argparse
from collections import deque
import fcntl
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import torch

from pm01.native_action_clock import HeldActionTeacher


class LabelTeacher(HeldActionTeacher):
    def collect(self, ref, seed, damping, trajectory=None):
        self.ref = ref
        self.hist = [deque(maxlen=10) for _ in range(5)]
        self.previous = np.zeros(24)
        self.examples = []
        result = self.measure(
            (seed, 0, damping, True, 1.3, 0.12), compensate=True, trajectory=trajectory
        )
        return result, self.examples

    def advance(self, state, position, damping):
        index = self.command_ticks // 2
        new_command = self.command_ticks % 2 == 0
        if new_command:
            obs = self.sdk.observations(state, self.ref, index, self.previous, self.hist)
        super().advance(state, position, damping)
        if new_command:
            self.previous = (self.held - self.sdk.offset) / self.sdk.scale
            if index + 45 < len(self.ref["future"]):
                self.examples.append((obs, self.previous.copy()))


def train(a, meta, train_keys, settings, matched=None):
    import wandb

    from pm01.evaluate import SDKWalk, build_references, settings as configuration
    from pm01.modalities import load_actor
    from pm01.paths import SDK, digest, write
    from pm01.sdk_training import save

    keys = sorted(k for k in train_keys if meta["cases"][k]["delay_ms"] == 0)
    if matched is None:
        data = joblib.load(a.bank / "train.pkl")
    else:
        data = joblib.load(a.out / "held_train.pkl")
        keys = matched["accepted"]
    cfg = configuration()
    sdk = SDKWalk(cfg)
    teacher = LabelTeacher(SDK, a.gait, a.teacher / "selected.npy", sdk)
    nominal = sdk.kd.copy()
    model = load_actor(a.policy)
    last = model.actor_module.decoders["g1_dyn"].module[-1]
    legs = [i for i, n in enumerate(sdk.names) if any(s in n for s in ("HIP_", "KNEE_", "ANKLE_"))]
    if len(legs) != 12 or not isinstance(last, torch.nn.Linear) or last.out_features != 24:
        raise ValueError("Expected the PM01 24-action decoder and twelve named leg actions")
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), {k: data[k] for k in keys})
    examples = []
    sources = {}
    with (
        tempfile.TemporaryDirectory() as folder,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="SONIC matched 50 Hz reference and leg action fit"
            if matched
            else "SONIC native leg action fit",
            dir=str(a.out),
            mode="disabled" if a.no_wandb else "online",
        ) as wb,
    ):
        for key in keys:
            row = meta["cases"][key]
            sdk.kd = nominal if row["damping"] == "nominal" else nominal.clip(*teacher.clamp)
            trace = Path(folder) / "label_rollout.npy" if matched is not None else None
            result, labeled = teacher.collect(
                refs[key], row["seed"], row["damping"], trajectory=trace
            )
            if trace is not None and digest(trace) != matched["sources"][key]["pose_sha256"]:
                raise ValueError(
                    f"Reference and action labels came from different SDK trajectories: {key}"
                )
            keep = result["fast"] and teacher.saturated == 0
            sources[key] = dict(accepted=keep, frames=len(labeled), rollout=result)
            if keep:
                examples.extend(labeled)
            wb.log(dict(teacher_clips=len(sources), accepted_training_frames=len(examples)))
        accepted = [k for k in keys if sources[k]["accepted"]]
        if len({meta["cases"][k]["seed"] for k in accepted}) < 4:
            raise ValueError("Insufficient qualified teacher starts for action fitting")
        hidden, residual = [], []
        capture = last.register_forward_pre_hook(
            lambda module, inputs: hidden.append(inputs[0].reshape(-1, module.in_features))
        )
        try:
            for start in range(0, len(examples), 128):
                batch = examples[start : start + 128]
                obs = {k: torch.cat([r[0][k] for r in batch]) for k in batch[0][0]}
                actions = model(obs).reshape(-1, 24)
                decoded = torch.nn.functional.linear(hidden[-1], last.weight, last.bias)
                if not torch.allclose(decoded, actions, atol=2e-5, rtol=1e-5):
                    raise ValueError("Final linear layer differs from the actor output")
                targets = torch.from_numpy(np.stack([r[1] for r in batch])).to(actions)
                residual.append((targets - actions)[:, legs])
        finally:
            capture.remove()
        x = torch.cat(hidden).double()
        x = torch.cat([x, x.new_ones((len(x), 1))], dim=1)
        y = torch.cat(residual).double()
        gram = x.T @ x
        ridge = settings["relative_ridge"] * gram.diagonal().mean()
        gram.diagonal().add_(ridge)
        coeff = torch.linalg.solve(gram, x.T @ y)
        correction = x @ coeff
        scale = min(
            1.0, settings["max_action_rms"] / max(correction.square().mean().sqrt().item(), 1e-12)
        )
        coeff *= scale
        last.weight[legs] += coeff[:-1].T.to(last.weight)
        last.bias[legs] += coeff[-1].to(last.bias)
        metrics = dict(
            parent_mse=y.square().mean().item(),
            candidate_mse=(y - scale * correction).square().mean().item(),
            action_scale=scale,
            frames=len(x),
        )
        if (
            not np.isfinite(list(metrics.values())).all()
            or metrics["candidate_mse"] >= metrics["parent_mse"]
        ):
            raise ValueError("Supervised fitting did not reduce leg action error")
        save(a.out / "last.pt", dict(policy=model.state_dict()))
        wb.summary.update(metrics)
        receipt = dict(
            **metrics,
            accepted=accepted,
            sources=sources,
            wandb=wb.url,
            checkpoint=digest(a.out / "last.pt"),
        )
        write(a.out / "fit.json", receipt)
        if not a.no_wandb:
            if matched is not None:
                wb.save(
                    str((a.out / "held_references.json").resolve()),
                    base_path=str(a.out.resolve()),
                    policy="now",
                )
            wb.save(
                str((a.out / "fit.json").resolve()), base_path=str(a.out.resolve()), policy="now"
            )
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "policy", "bank", "teacher", "gait", "retention-library", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument(
        "--matched-reference",
        action="store_true",
        help="Use the teacher's actual 50 Hz action trajectory for the future motion reference",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build and check the matched reference bank, then exit",
    )
    a = p.parse_args()
    if a.prepare_only and not a.matched_reference:
        p.error("--prepare-only requires --matched-reference")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    from pm01.native_student import reference_splits, validate_candidate
    from pm01.paths import digest, read, write

    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with (a.out / "run.lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta, train_keys, val_keys = reference_splits(a.bank)
        parent = digest(a.policy)
        settings = dict(
            bank=digest(a.bank / "bank.json"),
            teacher=digest(a.teacher / "selected.npy"),
            parent=parent,
            retention=digest(a.retention_library),
            relative_ridge=0.1,
            max_action_rms=0.20,
        )
        if a.matched_reference:
            settings["reference_clock"] = "held_action_50hz"
        decision = a.out / "decision.json"
        if settings["teacher"] != meta["teacher"] or (
            decision.exists() and read(decision) != settings
        ):
            raise ValueError("Input mismatch in native action fit")
        write(decision, settings)
        matched = None
        if a.matched_reference:
            from pm01.held_action_references import prepare

            matched = prepare(a, meta, train_keys)
            if a.prepare_only:
                return
        receipt = (
            read(a.out / "fit.json")
            if (a.out / "fit.json").is_file()
            else train(a, meta, train_keys, settings, matched)
        )
        if digest(a.out / "last.pt") != receipt["checkpoint"]:
            raise ValueError("Fitted checkpoint checksum mismatch")
        validate_candidate(a, meta["cases"], val_keys, len(receipt["accepted"]), parent)


if __name__ == "__main__":
    main()
