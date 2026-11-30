"""Fine-tune the SONIC decoder on verified native running references and score SDK rollouts."""

import argparse
import fcntl
import os
from pathlib import Path
import joblib
import numpy as np
import torch


def reference_splits(bank):
    from pm01.paths import digest, read

    meta = read(bank / "bank.json")
    table = meta["cases"]
    train_file = bank / "train.pkl"
    validation = bank / "validation.pkl"
    for split, path in [("train", train_file), ("validation", validation)]:
        if meta[split + "_sha256"] != digest(path):
            raise ValueError("Running reference library checksum mismatch")
    train_keys = {k for k, r in table.items() if r["split"] == "train" and r["qualified"]}
    val_keys = {k for k, r in table.items() if r["split"] == "validation"}
    if set(joblib.load(train_file)) != train_keys or set(joblib.load(validation)) != val_keys:
        raise ValueError("Running reference split does not match the audit")
    starts = lambda keys: {table[k]["seed"] for k in keys}
    if (
        len(starts(train_keys)) < 4
        or len(starts(val_keys)) < 2
        or starts(val_keys) & starts(train_keys)
    ):
        raise ValueError("Insufficient independently generated running trajectories")
    return meta, train_keys, val_keys


def run(a):
    from pm01.paths import digest, read, write
    from pm01.sdk_training import train

    meta, train_keys, val_keys = reference_splits(a.bank)
    settings = dict(
        teacher=meta["teacher"],
        inputs=digest(a.bank / "bank.json"),
        parent=digest(a.policy),
        updates=a.updates,
        envs=a.envs,
        retention_library=digest(a.retention_library),
    )
    decision = a.out / "decision.json"
    if decision.exists() and read(decision) != settings:
        raise ValueError("Use a different output for a different trial")
    write(decision, settings)
    if not (a.out / "complete.json").exists():
        train(
            "running",
            a.updates,
            a.envs,
            a.out,
            "pm01-native-running-student",
            a.project,
            not a.no_wandb,
            29201,
            32,
            bank=a.bank / "train.pkl",
            weights=dict.fromkeys(train_keys, 1.0),
            warmstart=a.policy,
            speed_command=dict.fromkeys(train_keys, (2.2, 0.0)),
            retain=True,
        )
    validate_candidate(a, meta["cases"], val_keys, len(train_keys), settings["parent"])


def validate_candidate(a, table, val_keys, training_clips, parent_sha):
    import wandb
    from pm01.evaluate import evaluate
    from pm01.modalities import load_actor
    from pm01.paths import digest, write
    from pm01.running import score_student

    outcome = score_student(a, {k: dict(heading=0.0) for k in val_keys}, a.bank, training_clips)
    motion_cases = outcome["cases"]
    reliable = {
        k
        for k in val_keys
        if table[k]["qualified"]
        and all(r["passed"] for r in motion_cases if r["model"] == "candidate" and r["key"] == k)
    }
    reliable_seeds = sorted({table[k]["seed"] for k in reliable})
    data = joblib.load(a.retention_library, mmap_mode="r")
    rows = [k for k in sorted(data) if "__A" in k]
    sample = np.random.default_rng(29202).permutation(rows)[:6].tolist()
    sample.extend(k for k in ("walk2_subject4_00", "walk2_subject4_01") if k in data)
    if not sample:
        raise ValueError("No retention motions in the supplied validation set")
    scores = {}
    torch.set_num_threads(1)
    for name, ck in [("parent", a.policy), ("candidate", a.out / "last.pt")]:
        scores[name] = evaluate(load_actor(ck), {k: data[k] for k in sample})

    def rank(rows):
        return sum(r["completed"] for r in rows), float(np.mean([r["survival_s"] for r in rows]))

    sufficient_coverage = len(sample) == 8 and {"walk2_subject4_00", "walk2_subject4_01"}.issubset(
        sample
    )
    retained = sufficient_coverage and all(
        rank([r for r in scores["candidate"] if (r["start"] == "official_stand") == standing])
        >= rank([r for r in scores["parent"] if (r["start"] == "official_stand") == standing])
        for standing in {r["start"] == "official_stand" for r in scores["parent"]}
    )
    dest = a.out / "student_validation.json"
    with wandb.init(
        project=a.project,
        group=os.getenv("PM01_GROUP"),
        name="SONIC native running and walking retention",
        dir=str(a.out),
        mode="disabled" if a.no_wandb else "online",
    ) as run:
        write(
            dest,
            dict(
                running=outcome["passed"],
                reliable_validation_seeds=reliable_seeds,
                retention_coverage_complete=sufficient_coverage,
                both_retained=retained,
                retention=scores,
                on_motion_validation=len(reliable_seeds) >= 2 and retained,
                policy_sha256=digest(a.out / "last.pt"),
                parent_sha256=parent_sha,
                wandb=run.url,
            ),
        )
        if not a.no_wandb:
            run.save(str(dest.resolve()), base_path=str(a.out.resolve()), policy="now")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "policy", "bank", "out", "retention-library"):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--updates", type=int, default=2048)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if min(a.envs, a.updates) < 1:
        p.error("Positive env and update counts required")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
