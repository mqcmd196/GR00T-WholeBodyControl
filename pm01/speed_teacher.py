"""Fit a privileged foot-placement teacher on fast training trajectories, then score held-out runs."""

import argparse
import fcntl
import os
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch


class FootTeacher:
    """Correct the frozen decoder's ankle placement using the floating-base plant's leg Jacobians."""

    def __init__(self, actor, gain, lead):
        self.actor, self.gain, self.lead = actor, gain, lead

    def at(self, obs, ref, tick, data, sdk):
        action = self.actor(obs)
        if self.gain == 0:
            return action
        t = min(tick + self.lead, len(ref["dof_pos"]) - 1)
        rel = (
            Rotation.from_quat(data.xquat[sdk.base], scalar_first=True)
            * Rotation.from_quat(ref["root_quat_w"][t], scalar_first=True).inv()
        )
        z, w = rel.as_quat()[2:]
        heading = Rotation.from_quat([0.0, 0.0, z, w])
        origin = data.xpos[sdk.base].copy()
        origin[2] = ref["root_pos_w"][t, 2]
        targets = origin + heading.apply(
            ref["body_pos_w"][t, sdk.ee_ref[:2]] - ref["root_pos_w"][t]
        )
        delta = np.zeros(24)
        J = np.empty((3, sdk.m.nv))
        for i, side in enumerate(["L", "R"]):
            body = sdk.ee[i]
            joints = [
                j
                for j, name in enumerate(sdk.names)
                if name.endswith("_" + side)
                and any(stem in name for stem in ("HIP", "KNEE", "ANKLE"))
            ]
            mujoco.mj_jacBody(sdk.m, data, J, None, body)
            jac = J[:, sdk.dq[joints]]
            error = targets[i] - data.xpos[body]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.02 * np.eye(3), error)
            delta[joints] = np.clip(self.gain * dq, -0.12, 0.12) / sdk.scale[joints]
        return action + action.new_tensor(delta)


@torch.inference_mode()
def experiment(args):
    from pm01.evaluate import SDKWalk, settings, build_references, simulate
    from pm01.modalities import load_actor
    from pm01.paths import SDK, digest, read, write
    import wandb

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    actor = load_actor(args.policy)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    gains = {"nominal": nominal, "sdk": nominal.clip(*clamp)}
    bank = read(args.bank / "bank.json")
    train = joblib.load(args.bank / "train.pkl")
    validation = joblib.load(args.bank / "validation.pkl")
    if set(train) & set(validation) or any(
        not bank[k]["qualified"] or not k.startswith("train-") for k in train
    ):
        raise ValueError("Use the qualified, split planner trajectories from pm01.running")
    if not all(k.startswith("validation-") for k in validation):
        raise ValueError("Invalid validation split")
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), {**train, **validation})
    keys = sorted(train)
    train_keys = [keys[i] for i in np.linspace(0, len(keys) - 1, min(5, len(keys)), dtype=int)]
    candidates = [(0.0, 0), (0.25, 0), (0.5, 0), (0.25, 2), (0.5, 2), (0.75, 2)]
    # Each candidate sees the same five train contexts at both extremes of the actuator envelope.
    plan = dict(
        controller=digest(args.policy),
        inputs={s: digest(args.bank / s) for s in ("train.pkl", "validation.pkl", "bank.json")},
        train_keys=train_keys,
        candidates=candidates,
        validation=list(sorted(validation)),
        selection="maximize sustained passes, then mean survival, on training only",
        criterion="two validation trajectories pass all six conditions over 10 s; median >=2, p10 >=1.7 during seconds 3–9",
    )
    if (args.out / "decision.json").exists() and read(args.out / "decision.json") != {
        **plan,
        "candidates": [list(c) for c in candidates],
    }:
        raise ValueError("The existing output directory belongs to a different test")
    write(args.out / "decision.json", plan)

    def score(keys, control, conditions):
        result = []
        for key in keys:
            heading = bank[key]["heading"]
            direction = np.array([np.cos(heading), np.sin(heading)])
            for name, ticks in conditions:
                sdk.kd = gains[name]
                row = simulate(sdk, cfg, control, refs[key], ticks)
                samples = np.asarray(row.pop("velocity_xy_m_s"))[150:450] @ direction
                median, p10 = (
                    (float(np.median(samples)), float(np.quantile(samples, 0.1)))
                    if len(samples) == 300
                    else (None, None)
                )
                result.append(
                    dict(
                        key=key,
                        delay_ms=20 * ticks,
                        damping=name,
                        median=median,
                        p10=p10,
                        passed=bool(
                            row["completed"] and median is not None and median >= 2 and p10 >= 1.7
                        ),
                        **row,
                    )
                )
        return result

    with wandb.init(
        project=args.project,
        name="pm01-privileged-running-teacher",
        dir=str(args.out),
        mode="disabled" if args.no_wandb else "online",
    ) as run:
        fits = []
        for gain, lead in candidates:
            cases = score(train_keys, FootTeacher(actor, gain, lead), [("nominal", 0), ("sdk", 2)])
            rank = (
                sum(r["passed"] for r in cases),
                float(np.mean([r["survival_s"] for r in cases])),
            )
            fits.append(dict(gain=gain, lead=lead, rank=rank, cases=cases))
            run.log(dict(gain=gain, lead_frames=lead, train_passes=rank[0], train_seconds=rank[1]))
            write(args.out / "fit.json", fits)
        best = max(fits, key=lambda e: e["rank"])
        conditions = [(name, t) for name in gains for t in (0, 1, 2)]
        parent = score(sorted(validation), actor, conditions)
        chosen = (
            score(sorted(validation), FootTeacher(actor, best["gain"], best["lead"]), conditions)
            if best["gain"]
            else parent
        )
        reliable = sum(all(c["passed"] for c in chosen if c["key"] == key) for key in validation)
        outcome = dict(
            selected={k: best[k] for k in ("gain", "lead", "rank")},
            parent=parent,
            teacher=chosen,
            reliable_trajectories=reliable,
            criterion_met=bool(best["gain"] and reliable >= 2),
            wandb_url=run.url,
        )
        run.summary.update(
            dict(
                parent_passes=sum(c["passed"] for c in parent),
                teacher_passes=sum(c["passed"] for c in chosen),
                reliable=reliable,
            )
        )
        write(args.out / "outcome.json", outcome)
        if not args.no_wandb:
            run.save(str(args.out / "outcome.json"), base_path=str(args.out), policy="now")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "bank", "policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    if args.sdk:
        os.environ["PM01_SDK"] = str(args.sdk.resolve())
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment(args)


if __name__ == "__main__":
    main()
