"""Measure a direct teacher on training walks to allocate a fixed walking sample budget."""

import argparse
from itertools import product
import math
import os
from pathlib import Path


def training_walks(manifest):
    return {r["key"]: float(r["weight"]) for r in manifest["clips"]
            if r["split"] == "train" and r["source"].endswith(".bvh") and r["key"].startswith("walk")}


def sampling_weights(original, cases):
    """Give half the mass its original distribution and half its failure-weighted distribution."""
    expected = set(product(("reference", "official_stand"), ("nominal", "sdk"), (0, 20, 40)))
    trials = {key: {} for key in original}
    for row in cases:
        slots = trials[row["clip"]]
        case = row["start"], row["damping"], row["delay_ms"]
        if case in slots or type(row["completed"]) is not bool:
            raise ValueError("Repeated case or invalid completion flag")
        slots[case] = row["completed"]
    if not original or any(set(slots) != expected for slots in trials.values()):
        raise ValueError("Each training walk needs both starts, both drives and all three delays")
    if not all(math.isfinite(v) and v > 0 for v in original.values()):
        raise ValueError("Invalid original walking weights")
    failures = {k: sum(not v for v in slots.values()) for k, slots in trials.items()}
    mass = sum(original.values())
    weighted = sum(original[k] * n for k, n in failures.items())
    if not weighted:
        return dict(original)
    return {k: w * (0.5 + 0.5 * mass * failures[k] / weighted) for k, w in original.items()}


def install_counts(env, weights):
    """Count sampled IDs and the motion active at each action. Column 0 holds all other clips."""
    import torch

    command = env.motion_command
    lib = command.motion_lib
    index = {key: i for i, key in enumerate(sorted(weights), 1)}
    groups = torch.tensor([index.get(key, 0) for key in lib.curr_motion_keys], device=command.motion_ids.device)
    counts = groups.new_zeros((2, len(index) + 1))
    sample = lib.sample_motions
    term = env.env.action_manager.get_term("joint_pos")
    process = term.process_actions

    def count_draws(n):
        ids = sample(n)
        selected = groups[ids]
        counts[0].scatter_add_(0, selected, torch.ones_like(selected))
        return ids

    def count_frames(actions):
        active = groups[command.motion_ids]
        counts[1].scatter_add_(0, active, torch.ones_like(active))
        return process(actions)

    lib.sample_motions = count_draws
    term.process_actions = count_frames
    return counts


def score(args):
    import joblib
    import wandb
    from pm01.paths import digest, read, write
    from pm01.teacher_validation import score_policy

    data = args.work / "data"
    prepared = read(args.work / "prepared.json")
    for name in ("train.pkl", "manifest.json"):
        if digest(data / name) != prepared["data/" + name]:
            raise ValueError("Training input differs from its preparation receipt")
    original = training_walks(read(data / "manifest.json"))
    if not original:
        raise ValueError("No recorded LAFAN training walks")
    checkpoint_sha = digest(args.checkpoint)
    train = joblib.load(data / "train.pkl", mmap_mode="r")
    keys = sorted(original)
    workers = min(args.workers, len(keys))
    chunks = [{k: train[k] for k in keys[i::workers]} for i in range(workers)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(project=args.project, group=os.getenv("PM01_GROUP"), name="PM01 training walk sampling",
                    dir=str(args.output.parent), mode="disabled" if args.no_wandb else "online") as run:
        scores = joblib.Parallel(n_jobs=workers)(
            joblib.delayed(score_policy)(args.checkpoint, chunk) for chunk in chunks
        )
        cases = [row for chunk in scores for row in chunk]
        weights = sampling_weights(original, cases)
        if digest(args.checkpoint) != checkpoint_sha:
            raise ValueError("Teacher changed during scoring")
        run.summary.update(dict(train_cases=len(cases), completed=sum(r["completed"] for r in cases)))
        write(args.output, dict(
            checkpoint_sha256=checkpoint_sha, train_sha256=prepared["data/train.pkl"],
            manifest_sha256=prepared["data/manifest.json"], cases=cases, weights=weights, wandb=run.url,
        ))
        if not args.no_wandb:
            run.save(str(args.output.resolve()), base_path=str(args.output.resolve().parent), policy="now")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    a.work = a.work.resolve()
    os.environ["PM01_WORK"] = str(a.work)
    score(a)


if __name__ == "__main__":
    main()
