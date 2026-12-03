"""Learn pitch and roll feedback for the command-specific jump in official PM01 simulation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import tempfile

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import SDKWalk, build_references, settings, simulate, stand_pose
from pm01.hop_command import BalancedHop, pitch_roll_joints
from pm01.hop_replay import HopStart
from pm01.hop_teacher import evaluate_jump
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import standing_reference


@torch.inference_mode()
def score(task):
    ms, gain, seed, p = task
    sdk.seed = seed
    sdk.kd = nominal if gain == "nominal" else nominal.clip(*clamp)
    ref = refs[str(ms)]
    learner = BalancedHop(actor, standing, bank, ms, p, joints)
    r = simulate(sdk, cfg, learner, ref, ms // 20)
    r.pop("velocity_xy_m_s")
    physics = evaluate_jump(sdk.heights, sdk.contacts, sdk.posture, sdk.feet, expected_frames=len(ref["future"]))
    r.update(physics)
    term = r["first_failure"]
    error = max(term["errors"].values()) if term else 0
    return dict(
        delay_ms=ms,
        damping=gain,
        seed=seed,
        qualified=r["success"] and r["completed"],
        training_score=float(
            2 * (r["success"] and r["completed"])
            + r["frames"] / len(ref["future"])
            + 0.12 * min(0.10, r["clearance_m"]) / 0.10
            + 0.22 * r["feet_only_landing_and_hold"]
            + 0.2 * r["stable_end"]
            - 0.015 * min(2, error)
        ),
        **r,
    )


def run(a):
    global cfg, sdk, actor, standing, bank, nominal, clamp, refs, joints
    torch.set_num_threads(1)
    study = read(a.model / "fit.json")
    if (
        digest(a.model / "command.npz") != study["command"]
        or digest(a.policy) != study["standing_controller"]
        or digest(a.sources) != study["sources"]
    ):
        raise ValueError("Changed command inputs")
    cfg = settings()
    sdk = HopStart(cfg, stand_pose(SDKWalk(cfg).names))
    actor = load_actor(a.policy)
    standing = standing_reference(sdk)
    nominal = sdk.kd.copy()
    joints = pitch_roll_joints(sdk)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    motions = {}
    for b in read(a.sources)["bands"]:
        f = a.sources.parent / b["reference"]
        if b["split"] != "train" or digest(f) != b["sha256"]:
            raise ValueError("Changed hop command")
        motions[str(b["delay_ms"])] = joblib.load(f)
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), motions)
    with np.load(a.model / "command.npz", allow_pickle=False) as data:
        bank = dict(data)
    a.out.mkdir(parents=True, exist_ok=False)
    train = [(g, s) for g in ("sdk", "nominal") for s in (258141, 322955)]
    fresh = [(ms, g, s) for ms in (0, 20, 40) for g in ("sdk", "nominal") for s in (730418, 551328, 76241, 15163)]
    write(
        a.out / "plan.json",
        dict(
            train=train,
            validation=fresh,
            simulation_only=True,
            parent=study,
            generations=a.generations,
            workers=a.workers,
        ),
    )
    rng = np.random.default_rng(556170)
    lim = np.array([1.3, 1.3, 0.25, 0.25, 1.2, 0.25])
    selected = {}
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("fork")) as pool:
        for ms in (0, 20, 40):
            mean = np.zeros(len(lim))
            std = 0.40 * lim
            best = -np.inf
            winner = mean.copy()
            history = []
            for gen in range(a.generations):
                samples = rng.normal(mean, std, (10, len(lim))).clip(-lim, lim)
                samples[0] = winner
                rows = list(pool.map(score, [(ms, g, s, v) for v in samples for g, s in train]))
                perf = np.array([r["training_score"] for r in rows]).reshape(len(samples), len(train))
                rank = 0.6 * perf.min(1) + 0.4 * perf.mean(1)
                idx = rank.argmax()
                if rank[idx] > best:
                    best = float(rank[idx])
                    winner = samples[idx].copy()
                top = samples[np.argsort(rank)[-3:]]
                mean = 0.15 * mean + 0.85 * top.mean(0)
                std = np.maximum(0.035 * lim, 0.3 * std + 0.7 * top.std(0))
                history.append(
                    dict(
                        generation=gen,
                        score=best,
                        parameters=winner.tolist(),
                        cases=rows[idx * len(train) : (idx + 1) * len(train)],
                    )
                )
                write(a.out / f"train-{ms}.json", history)
            selected[ms] = winner.tolist()
        write(a.out / "selection.json", dict(by_delay=selected, source=study["command"]))
        output = {}
        for label in ("fixed", "feedback"):
            cases = list(
                pool.map(
                    score, [(ms, g, s, np.zeros(6) if label == "fixed" else selected[ms]) for ms, g, s in fresh]
                )
            )
            output[label] = dict(cases=cases, passed=sum(r["qualified"] for r in cases), conditions=len(cases))
        write(a.out / "audit.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("policy", "sources", "model", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--generations", type=int, default=8)
    args = parser.parse_args()
    if min(args.workers, args.generations) < 1:
        parser.error("Positive generations and workers required")
    run(args)
