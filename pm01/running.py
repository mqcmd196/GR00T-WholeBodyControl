"""Train on sustained planner-generated runs and compare on disjoint commands and initial states."""

import argparse
import os
from pathlib import Path
import tempfile
import numpy as np
import joblib
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "policy", "train-context", "validation-context", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--planner", type=Path)
    p.add_argument(
        "--retain",
        action="store_true",
        help="Train only the decoder output with a parent action penalty and both gain profiles",
    )
    p.add_argument("--updates", type=int, default=128)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args()
    if a.envs < 1 or a.updates < 1:
        p.error("Positive updates and envs are required")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    if a.sdk:
        os.environ["PM01_SDK"] = str(a.sdk.resolve())
    from pm01.paths import digest, write, read
    from pm01.planner import Planner, generate
    from pm01.bones_retarget import Retargeter, load_csv
    from pm01.sdk_training import train
    import fcntl

    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = dict(
        parent=digest(a.policy),
        train_context=digest(a.train_context),
        validation_context=digest(a.validation_context),
        retain=a.retain,
        updates=a.updates,
        envs=a.envs,
        train_seed=100,
        validation_seed=5100,
        steps_per_env=24,
        criterion="At least two validation references complete 10 s with 3-9 s median >=2 and p10 >=1.7 under all six gain/delay settings; retain existing walking before deploying a specialist",
    )
    if spec["train_context"] == spec["validation_context"]:
        raise ValueError("Use independent recordings for initial planner context")
    if (a.out / "decision.json").exists() and read(a.out / "decision.json") != spec:
        raise ValueError("Experiment parameters changed")
    write(a.out / "decision.json", spec)
    if not (a.out / "bank.json").exists():
        conv = Retargeter()
        planner = Planner(a.planner)
        table = {}
        for split, n, source, seed0 in [
            ("train", 32 if a.retain else 8, a.train_context, 100),
            ("validation", 3, a.validation_context, 5100),
        ]:
            raw = load_csv(source, conv.gnames)[0]
            packed = {}
            for i in range(n):
                seed = seed0 + i
                speed = ([2.4, 2.6, 2.8] if a.retain and split == "train" else [2.2, 2.3, 2.4])[
                    i % 3
                ]
                heading = [0.0, 0.12, -0.12][i % 3]
                context = raw[[0, 2, 3, 5]].copy()
                seq = generate(planner, context, [(10.1, speed, heading, heading)], seed)
                clip, quality = conv.convert(seq)
                vel = np.diff(clip["root_trans_offset"][:, :2], axis=0) * 50
                v = vel[150:450] @ np.array([np.cos(heading), np.sin(heading)])
                qualified = quality["accepted"] and np.median(v) >= 2 and np.quantile(v, 0.1) >= 1.7
                key = f"{split}-{seed}"
                table[key] = dict(
                    speed=speed,
                    heading=heading,
                    qualified=bool(qualified),
                    geometry=quality,
                    median=float(np.median(v)),
                    p10=float(np.quantile(v, 0.1)),
                )
                # All preregistered validation references stay visible, including poor plans.
                if qualified or split == "validation":
                    packed[key] = clip
            joblib.dump(packed, a.out / (split + ".pkl"))
        write(a.out / "bank.json", table)
    table = read(a.out / "bank.json")
    chosen = {
        k: (r["speed"], r["heading"])
        for k, r in table.items()
        if k.startswith("train") and r["qualified"]
    }
    if not chosen or (a.retain and len(chosen) < 4):
        write(
            a.out / "outcome.json",
            dict(
                qualified_training_clips=len(chosen),
                criterion_met=False,
                reason="insufficient qualified training references",
            ),
        )
        return
    if not (a.out / "complete.json").exists():
        train(
            "running",
            a.updates,
            a.envs,
            a.out,
            "pm01-planned-running",
            a.project,
            not a.no_wandb,
            100,
            32,
            bank=a.out / "train.pkl",
            weights=dict.fromkeys(chosen, 1.0),
            speed_command=chosen,
            warmstart=a.policy,
            retain=a.retain,
        )
    score_student(a, table, a.out, len(chosen))


def score_student(a, table, bank, training_clips):
    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.modalities import load_actor
    from pm01.paths import SDK, write
    from omegaconf import OmegaConf
    import wandb

    data = joblib.load(bank / "validation.pkl")
    cfg = settings()
    sdk = SDKWalk(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), data)
    results = []
    for name, ck in [("parent", a.policy), ("candidate", a.out / "last.pt")]:
        actor = load_actor(ck)
        for key, ref in refs.items():
            heading = table[key]["heading"]
            direction = np.array([np.cos(heading), np.sin(heading)])
            for gain, kd in [("nominal", nominal), ("sdk", nominal.clip(*clamp))]:
                sdk.kd = kd
                for tick in range(3):
                    with torch.inference_mode():
                        result = simulate(sdk, cfg, actor, ref, tick)
                    v = np.asarray(result.pop("velocity_xy_m_s"))[150:450] @ direction
                    full = len(v) == 300
                    results.append(
                        dict(
                            model=name,
                            key=key,
                            delay_ms=tick * 20,
                            gains=gain,
                            median=float(np.median(v)) if full else None,
                            p10=float(np.quantile(v, 0.1)) if full else None,
                            passed=bool(
                                full
                                and result["completed"]
                                and np.median(v) >= 2
                                and np.quantile(v, 0.1) >= 1.7
                            ),
                            **result,
                        )
                    )
    counts = {
        n: sum(r["passed"] for r in results if r["model"] == n) for n in ("parent", "candidate")
    }
    reliable = sum(
        all(r["passed"] for r in results if r["model"] == "candidate" and r["key"] == k)
        for k in refs
    )
    outcome = dict(
        qualified_training_clips=training_clips,
        cases=results,
        passed=counts,
        criterion_met=reliable >= 2,
    )
    with wandb.init(
        project=a.project,
        name="pm01-planned-running-validation",
        dir=str(a.out),
        mode="disabled" if a.no_wandb else "online",
    ) as run:
        run.summary.update(counts)
        outcome["wandb_url"] = run.url
        write(a.out / "outcome.json", outcome)
        if not a.no_wandb:
            run.save(str(a.out / "outcome.json"), base_path=str(a.out), policy="now")
    return outcome


if __name__ == "__main__":
    main()
