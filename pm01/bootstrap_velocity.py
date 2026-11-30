"""Rebuild the native speed prior from a released EngineAI walking policy and zero residual."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import wandb

from pm01 import native_speed


def simulate(task):
    w, condition, reward = task
    seed, delay, profile = condition
    ctl = native_speed.teacher
    ctl.residual = w
    state = ctl.start(seed, delay)
    state.bootstrap_cost = 0.0 if reward else None
    kd = ctl.kd if profile == "nominal" else ctl.kd.clip(*ctl.clamp)
    total = 0.0
    end = 700 if reward else 1000
    positions = []
    for tick in range(end + 1):
        if not reward and 300 <= tick <= 900 and tick % 2 == 0:
            positions.append(float(state.data.qpos[0]))
        imu = Rotation.from_quat(state.data.sensor("imu_quaternion").data, scalar_first=True)
        gravity = imu.inv().apply([0.0, 0.0, -1.0])
        fallen = state.data.qpos[2] < 0.48 or gravity[2] > -0.7
        if fallen or tick == end:
            break
        ctl.step(state, tick, kd, False, 1.0, 0.0, False)
        if not reward:
            continue
        goal = min(tick / 200, 1.0) * 2.2
        vx, vy = state.data.qvel[:2]
        total += (
            0.35
            + 0.60 * (1 - min(abs(goal - vx) / 2.2, 1.5))
            + 0.05 * (-gravity[2])
            - 0.10 * min(abs(vy), 1.0)
            - 0.08 * min(abs(imu.as_euler("zyx")[0]), 1.0)
        )
    if not reward:
        # The training objective samples root position at 50 Hz. Use the same
        # differences before ranking mirrored perturbations at each generation.
        speeds = np.diff(positions) * 50
        valid = len(speeds) == 300
        median = float(np.median(speeds)) if valid else None
        decile = float(np.quantile(speeds, 0.1)) if valid else None
        return dict(
            completed=not fallen,
            seconds=tick * 0.01,
            mean_mps=float(speeds.mean()) if valid else None,
            median_mps=median,
            p10_mps=decile,
            fast=bool(not fallen and valid and median >= 2 and decile >= 1.7),
        )
    return total / 700 - 0.1 * state.bootstrap_cost / max(1, round(state.data.time * 100))


def margin(row):
    return (
        min(row["median_mps"] - 2, row["p10_mps"] - 1.7)
        if row["completed"]
        else -3 + 0.08 * row["seconds"]
    )


def evaluate(pool, w, conditions):
    rows = list(pool.map(simulate, [(w, c, False) for c in conditions]))
    return dict(
        healthy=sum(r["completed"] for r in rows),
        fast=sum(r["fast"] for r in rows),
        speed=float(np.mean([r["mean_mps"] if r["completed"] else 0 for r in rows])),
        margin=float(np.mean([margin(r) for r in rows])),
    )


def input_recipe(sdk, gait):
    config = gait / "assets/config/pm01_edu"
    files = {
        "bootstrap": Path(__file__),
        "plant": Path(native_speed.__file__),
        "scene": sdk / "assets/resource/pm01_edu.xml",
        "model": config / "rl_lab/policies/pm01_amp_walk.mnn",
        "controls": config / "rl_lab/default.yaml",
        "joints": config / "model/default.yaml",
        "stand": config / "pd_stand/robot.yaml",
        "drive": sdk / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml",
    }
    return {name: native_speed.sha(path) for name, path in files.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("sdk", "gait", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    a = p.parse_args()
    if a.workers < 1:
        p.error("Positive worker count required")
    a.out.mkdir(parents=True, exist_ok=True)
    warm = np.zeros((12, 45))
    profiles = ("nominal", "sdk")
    with (
        (a.out / "bootstrap.lock").open("a") as lock,
        ProcessPoolExecutor(
            a.workers, initializer=native_speed.init_worker, initargs=(a.sdk, a.gait, None)
        ) as pool,
        wandb.init(
            project=a.project,
            group=os.getenv("PM01_GROUP"),
            name="PM01 native speed from public walking weights",
            dir=str(a.out),
            mode="disabled" if a.no_wandb else "online",
        ) as run,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recipe = input_recipe(a.sdk, a.gait)
        plan = a.out / "recipe.json"
        if plan.exists() and json.loads(plan.read_text()) != recipe:
            raise ValueError("The velocity recipe or its inputs changed. Use a different --out.")
        plan.write_text(json.dumps(recipe, indent=2) + "\n")
        complete = a.out / "complete.json"
        if (
            complete.is_file()
            and (a.out / "selected.npy").is_file()
            and json.loads(complete.read_text())["weights_sha256"]
            == native_speed.sha(a.out / "selected.npy")
        ):
            return
        trace = []
        for stage, generations in enumerate((16, 48, 32), 1):
            weights_file = a.out / f"stage_{stage}.npy"
            receipt = a.out / f"stage_{stage}.json"
            if receipt.is_file() and weights_file.is_file():
                saved = json.loads(receipt.read_text())
                if saved["sha256"] != native_speed.sha(weights_file):
                    raise ValueError("Velocity stage weight checksum mismatch")
                warm = np.load(weights_file, allow_pickle=False)
                trace.extend(saved["trace"])
                continue
            rng = np.random.default_rng((20261129, 20261130, 20261201)[stage - 1])
            if stage == 3:
                validation = [
                    (seed, d, k) for seed in (71001, 71002) for k in profiles for d in (0, 20)
                ]
            else:
                first = 701 if stage == 1 else 1701
                validation = [(first + i, i * 20, k) for k in profiles for i in range(2)]
            w = warm.copy()
            best = evaluate(pool, w, validation)
            picked = 0
            kept = 0

            def rank(r):
                return (r["healthy"], r["fast"], r["margin"] if stage == 3 else r["speed"])

            for gen in range(1, generations + 1):
                dirs = rng.standard_normal((8, 12, 45))
                tasks = []
                for j, v in enumerate(dirs):
                    start = (10000, 30000, 80000)[stage - 1] + 8 * gen + j
                    delay = (
                        20 * ((gen + j // 2) % 2)
                        if stage == 3
                        else 10 * ((gen + j // 2) % (stage + 1))
                    )
                    c = (start, delay, profiles[(gen + j) % 2])
                    for sign in (1, -1):
                        tasks.append(
                            (w + sign * (0.05 if stage == 1 else 0.035) * v, c, stage != 3)
                        )
                out = list(pool.map(simulate, tasks))
                pair = np.array([margin(o) for o in out] if stage == 3 else out).reshape(8, 2)
                elite = np.argsort(pair.max(axis=1))[-4:]
                spread = pair[elite].std()
                update = (
                    np.zeros_like(w)
                    if spread < 1e-8
                    else np.einsum("i,ijk->jk", pair[elite, 0] - pair[elite, 1], dirs[elite])
                    / (4 * spread)
                )
                proposed = w + (0.045 if stage == 1 else 0.025) * update
                accept = True
                if stage > 1:
                    guards = [
                        ((40000 + 2 * gen + i) if stage == 2 else (90000 + gen), i * 20, k)
                        for i in range(2)
                        for k in profiles
                    ]
                    before, after = [evaluate(pool, value, guards) for value in (w, proposed)]
                    key = "speed" if stage == 2 else "margin"
                    accept = (
                        after["healthy"] == 4
                        and after[key] >= before[key] + 0.01
                        and (stage == 2 or after["fast"] >= before["fast"])
                    )
                if accept:
                    w = proposed
                    kept += 1
                if gen % 4 == 0 and (stage != 2 or gen in (4, 8, 12, 16, 24, 32, 40, 48)):
                    check = evaluate(pool, w, validation)
                    better = (
                        check["speed"] > best["speed"] if stage == 1 else rank(check) > rank(best)
                    )
                    if check["healthy"] == len(validation) and better:
                        best = check
                        warm = w.copy()
                        picked = gen
                    run.log(dict(stage=stage, generation=gen, selected=picked, **check))
                trace.append(dict(stage=stage, generation=gen, accepted=accept, selected=picked))
                tmp = a.out / "progress.tmp"
                tmp.write_text(json.dumps(trace))
                tmp.replace(a.out / "progress.json")
                if (stage == 1 and gen == 8 and not picked) or (
                    stage > 1 and gen == 16 and not kept
                ):
                    break
            np.save(weights_file, warm)
            tmp = receipt.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(
                        sha256=native_speed.sha(weights_file),
                        trace=[r for r in trace if r["stage"] == stage],
                    )
                )
            )
            tmp.replace(receipt)
        np.save(a.out / "selected.npy", warm)
        selected = native_speed.sha(a.out / "selected.npy")
        (a.out / "complete.json").write_text(
            json.dumps(dict(weights_sha256=selected, stages=trace, wandb=run.url), indent=2) + "\n"
        )
        if not a.no_wandb:
            for file in ("selected.npy", "complete.json"):
                run.save(
                    str((a.out / file).resolve()), base_path=str(a.out.resolve()), policy="now"
                )


if __name__ == "__main__":
    main()
