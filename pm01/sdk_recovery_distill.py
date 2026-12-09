"""Distill an explicit floor-recovery command on physical SDK states at 50 Hz."""

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf
import torch
import wandb

from pm01.evaluate import settings
from pm01.floor_stand_handoff import StandingProbe, StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def fit_output(examples, layer):
    """Fit a correction to the parent action. Give each training motion equal weight."""
    width = layer.in_features + 1
    gram = torch.zeros(width, width, dtype=torch.float64)
    target = torch.zeros(width, layer.out_features, dtype=torch.float64)
    for batches in examples.values():
        hidden = torch.cat([x for x, _ in batches]).double()
        residual = torch.cat([y for _, y in batches]).double()
        if not torch.isfinite(hidden).all() or not torch.isfinite(residual).all():
            raise ValueError("Nonfinite SDK demonstration")
        x = torch.cat([hidden, hidden.new_ones(len(hidden), 1)], dim=1)
        gram += (x.T @ x) / len(x)
        target += (x.T @ residual) / len(x)
    if not examples:
        raise ValueError("No successful SDK demonstrations")
    gram.diagonal().add_(0.05 * gram.diagonal().mean())
    return torch.linalg.solve(gram, target).to(layer.weight)


class LabelledRise:
    def __init__(self, ordinary, driver, teacher, layer):
        self.ordinary = ordinary
        self.driver = driver
        self.teacher = teacher
        self.layer = layer
        self.samples = []

    def __call__(self, obs):
        # Capture the input to the ordinary output head. Its arm-height correction
        # remains present in the base action used to form the supervised residual.
        captured = []
        with self.layer.register_forward_pre_hook(lambda _, args: captured.append(args[0])):
            base = self.ordinary(obs)
        expert = self.teacher(obs)
        self.samples.append((captured[0].reshape(1, -1), (expert.clamp(-20, 20) - base).reshape(1, 24)))
        return expert if self.driver is self.teacher else self.driver(obs)


@torch.inference_mode()
def train(a):
    torch.set_num_threads(1)
    panel = read(a.plan)["motions"]
    if not panel or any(r["split"] != "train" for r in panel) or len({r["key"] for r in panel}) != len(panel):
        raise ValueError("Use distinct floor references from the training split")
    if not a.seeds or len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0:
        raise ValueError("Use distinct nonnegative training seeds")
    if a.output.exists():
        raise FileExistsError(a.output)
    cfg = settings()
    refs = load_floor_references(cfg, panel)
    ordinary = load_actor(a.parent)
    teacher = load_actor(a.teacher, student=False)
    student = load_actor(a.parent)
    head = ordinary.actor_module.decoders["g1_dyn"].module[-1]
    fitted = student.actor_module.decoders["g1_dyn"].module[-1]
    if not isinstance(head, torch.nn.Linear) or head.out_features != 24:
        raise ValueError("Expected a 24-action SONIC linear head")
    sdk = StandingProbe(cfg)
    gains = sdk.kd.copy()
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk_gain = gains.clip(*clamp.joint_override_converter_param.damping_clamp)
    examples = defaultdict(list)
    parent = torch.load(a.parent, weights_only=True, map_location="cpu", mmap=True)
    config = dict(parent=digest(a.parent), teacher=digest(a.teacher), panel=digest(a.plan), seeds=a.seeds,
                  relative_ridge=0.05, joints=list(sdk.names), training_keys=sorted(refs))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        with wandb.init(project=a.project, group="pm01-sdk-recovery", id=a.run_id, resume="never",
                        dir=str(a.output.parent), config=config, mode="disabled" if a.no_wandb else "online") as wb:
            rounds = {}
            for it, driver in enumerate((teacher, student), 1):
                cases = []
                for key, source in refs.items():
                    trajectory = final_pose_hold(source)
                    for seed in a.seeds:
                        sdk.seed = seed
                        for damping, gain in (("sdk", sdk_gain), ("nominal", gains)):
                            sdk.kd = gain
                            for ms in (0, 20, 40):
                                labels = LabelledRise(ordinary, driver, teacher, head)
                                command = StandHandoff(labels, ordinary, len(source["future"]))
                                outcome = measure_hold(sdk, cfg, command, trajectory, ms)
                                # A failed rise may continue to receive actions during the stand
                                # window. Only label actions up to the initial reference boundary.
                                samples = labels.samples[:command.end]
                                use = outcome["strict_hold"] if it == 1 else True
                                if use and samples:
                                    examples[key].append(tuple(torch.cat(col) for col in zip(*samples, strict=True)))
                                cases.append(dict(clip=key, seed=seed, damping=damping, delay_ms=ms,
                                                  labeled_frames=len(samples) if use else 0, **outcome))
                if examples.keys() != refs.keys():
                    raise ValueError("Each specified training recording needs a witnessed demonstration")
                coeff = fit_output(examples, head)
                fitted.weight.copy_(head.weight + coeff[:-1].T)
                fitted.bias.copy_(head.bias + coeff[-1])
                checkpoint = stage / f"pass-{it}.pt"
                raw = student.actor if "arm_tracking" in parent else student
                torch.save({**parent, "policy": raw.state_dict()}, checkpoint)
                rounds[it] = dict(checkpoint_sha256=digest(checkpoint), cases=cases,
                                  frames={k: sum(len(x) for x, _ in batches) for k, batches in examples.items()})
                wb.log(dict(fit_pass=it, labeled_frames=sum(rounds[it]["frames"].values()),
                            driver_standing_holds=sum(r["strict_hold"] for r in cases)))
            write(stage / "complete.json", dict(inputs=config, rounds=rounds, wandb=wb.url))
        stage.rename(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("plan", "parent", "teacher", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--run-id", required=True)
    p.add_argument("--no-wandb", action="store_true")
    train(p.parse_args())
