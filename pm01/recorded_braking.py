"""Find sustained travel followed by a quiet stance in training recordings and score the SDK robot."""

import argparse
import os
from pathlib import Path
import re
import tempfile

import joblib
import numpy as np
import torch

from pm01.run_stop import score


def find_transition(item):
    fps = int(item["fps"])
    root = item["root_trans_offset"]
    velocity = np.diff(root[:, :2], axis=0) * fps
    window = 2 * fps
    stride = max(1, fps // 5)
    for t in range(0, len(velocity) - 2 * window + 1, stride):
        run = velocity[t : t + window]
        heading = run.mean(axis=0)
        magnitude = np.linalg.norm(heading)
        if magnitude < 1.5:
            continue
        heading /= magnitude
        p10, median = np.quantile(run @ heading, (0.1, 0.5))
        if median < 2.0 or p10 < 1.7:
            continue
        last_start = min(len(velocity) - window, t + window + 3 * fps)
        for s in range(t + window, last_start + 1, stride):
            if np.linalg.norm(velocity[s : s + window], axis=1).mean() > 0.15:
                continue
            hold = root[s : s + window + 1]
            if (
                hold[:, 2].min() >= 0.68
                and np.linalg.norm(hold[:, :2] - hold[0, :2], axis=1).max() <= 0.20
            ):
                return dict(run_start_s=t / fps, hold_start_s=s / fps, heading=heading.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "data", "policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument(
        "--direct-teacher",
        action="store_true",
        help="Evaluate the PM01 reference teacher before SONIC distillation",
    )
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    from omegaconf import OmegaConf
    import wandb

    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.modalities import load_actor
    from pm01.paths import SDK, digest, read, write

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    controller = load_actor(args.policy, student=not args.direct_teacher)
    label = "Direct-reference teacher" if args.direct_teacher else "SONIC"
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk_gain = nominal.clip(*clamp.joint_override_converter_param.damping_clamp)
    manifest = args.data / "manifest.json"
    matches = [
        r
        for r in read(manifest)["clips"]
        if r["split"] == "train" and re.search("run|jog|sprint|brak|decel", r["key"], re.IGNORECASE)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    inputs, cases = {}, []
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.inference_mode(),
        wandb.init(
            project=args.project,
            group=os.getenv("PM01_GROUP"),
            name=f"{label} braking on recorded training motion",
            dir=str(args.out.parent),
            mode="disabled" if args.no_wandb else "online",
        ) as wb,
    ):
        for row in matches:
            key = row["key"]
            path = args.data / "clips" / (key + ".pkl")
            obj = joblib.load(path)
            item = obj if "fps" in obj else obj[key]
            transition = find_transition(item)
            if transition is None:
                continue
            inputs[key] = dict(subject=row["subject"], clip_sha256=digest(path), **transition)
            ref = build_references(cfg, Path(tmp), {key: item})[key]
            t, s = (round(50 * transition[k]) for k in ("run_start_s", "hold_start_s"))
            if len(ref["future"]) <= s + 100:
                raise ValueError(f"Incomplete converted braking motion {key}")
            windows = dict(
                run_ticks=(t, t + 100), hold_ticks=(s, s + 100), heading=transition["heading"]
            )
            inputs[key]["reference_score"] = score(ref["root_pos_w"][:, :2], True, **windows)
            for profile, gain in (("nominal", nominal), ("sdk", sdk_gain)):
                sdk.kd = gain
                for delay in (0, 20, 40):
                    sim = simulate(
                        sdk, cfg, controller, ref, delay // 20, steps=s + 100, record_root=True
                    )
                    results = score(sim["root_xy_m"], sim["completed"], **windows)
                    cases.append(
                        dict(
                            clip=key,
                            delay_ms=delay,
                            damping=profile,
                            **results,
                            survival_s=sim["survival_s"],
                            first_failure=sim["first_failure"],
                        )
                    )
            wb.log(dict(measured_training_clips=len(inputs)))
        counts = {
            k: sum(r[k] for r in cases)
            for k in ("fast", "completed", "stopped", "fast_and_stopped")
        }
        coverage = dict(
            speed_window_measured=sum(r["median_mps"] is not None for r in cases),
            hold_window_measured=sum(r["hold_mean_speed_mps"] is not None for r in cases),
        )
        write(
            args.out,
            dict(
                split="train",
                manifest_sha256=digest(manifest),
                named_clips=len(matches),
                policy=digest(args.policy),
                controller=label,
                selected=inputs,
                cases=cases,
                summary=counts,
                measurement_coverage=coverage,
                wandb=wb.url,
            ),
        )
        if not args.no_wandb:
            wb.summary.update(counts)
            wb.summary.update(coverage)
            wb.save(str(args.out.resolve()), base_path=str(args.out.parent.resolve()), policy="now")


if __name__ == "__main__":
    main()
