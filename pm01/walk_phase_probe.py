"""Locate walking failures by restarting short SDK rollouts along the same reference."""

import argparse
import os
from pathlib import Path


def run_clips(checkpoint, motions, continuous):
    import tempfile

    from omegaconf import OmegaConf
    import torch

    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.models import build
    from pm01.paths import SDK

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    actor = build(False).eval()
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["policy"])
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    nominal = sdk.kd.copy()
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), motions)
    rows = []
    with torch.inference_mode():
        for key, ref in refs.items():
            length = len(ref["future"])
            for begin in range(0, length, 100):
                # Keep future targets beyond the scored interval, including the original end clamp.
                view = {name: values[begin:] for name, values in ref.items()}
                view["future"] = view["future"] - begin
                steps = min(100, length - begin)
                for drive, kd in (("nominal", nominal), ("sdk", nominal.clip(*clamp))):
                    sdk.kd = kd
                    for ticks in range(3):
                        baseline = continuous[key, drive, 20 * ticks]
                        failed = None if baseline["completed"] else round(50 * baseline["survival_s"]) - 1
                        result = simulate(sdk, cfg, actor, view, ticks, steps=steps)
                        if begin == 0:
                            expected = failed is None or failed >= steps
                            if result["completed"] != expected or (
                                not expected
                                and (
                                    result["survival_s"] != baseline["survival_s"]
                                    or result["first_failure"]["reasons"] != baseline["first_failure"]["reasons"]
                                )
                            ):
                                raise ValueError(f"First window failed to reproduce {key}, {drive}, {ticks}")
                        rows.append(
                            dict(
                                clip=key,
                                damping=drive,
                                delay_ms=20 * ticks,
                                begin=begin,
                                frames=steps,
                                original_failure_frame=failed,
                                completed=result["completed"],
                                survival_s=result["survival_s"],
                                first_failure=result["first_failure"],
                            )
                        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "checkpoint", "train-baseline", "validation-baseline", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    os.environ["PM01_WORK"] = str(args.work.resolve())
    import joblib
    import wandb

    from pm01.paths import DATA, digest, read, write

    sha = digest(args.checkpoint)
    inputs = read(args.work / "prepared.json")
    manifest = DATA / "manifest.json"
    if digest(manifest) != inputs["data/manifest.json"]:
        raise ValueError("Dataset manifest changed")
    rows = []
    baselines = {}
    for split, path, sha_field, detector in (
        ("train", args.train_baseline, "checkpoint_sha256", "train_sha256"),
        ("validation", args.validation_baseline, "teacher_sha256", "library_sha256"),
    ):
        data = DATA / (split + ".pkl")
        baseline = read(path)
        if (
            digest(data) != inputs["data/" + data.name]
            or baseline[detector] != inputs["data/" + data.name]
            or baseline[sha_field] != sha
        ):
            raise ValueError(f"Checkpoint or {split} data differs from continuous SDK reference")
        keys = sorted(
            r["key"]
            for r in read(manifest)["clips"]
            if r["split"] == split and r["source"].endswith(".bvh") and r["key"].startswith("walk")
        )
        continuous = {
            (r["clip"], r["damping"], r["delay_ms"]): r
            for r in baseline["cases"]
            if r["start"] == "reference" and r["clip"] in keys
        }
        if not keys or len(continuous) != 6 * len(keys):
            raise ValueError(f"Incomplete {split} continuous walking panel")
        motions = joblib.load(data, mmap_mode="r")
        count = min(args.workers, len(keys))
        parts = joblib.Parallel(n_jobs=count)(
            joblib.delayed(run_clips)(args.checkpoint, {k: motions[k] for k in keys[i::count]}, continuous)
            for i in range(count)
        )
        for part in parts:
            rows.extend(dict(split=split, **r) for r in part)
        baselines[split] = digest(path)
    if digest(args.checkpoint) != sha:
        raise ValueError("Checkpoint changed during playback")
    stats = {}
    for split in baselines:
        failures = [
            r
            for r in rows
            if r["split"] == split
            and r["original_failure_frame"] is not None
            and r["begin"] <= r["original_failure_frame"] < r["begin"] + r["frames"]
        ]
        later = [r for r in failures if r["begin"] > 0]
        stats[split] = dict(
            first_window_failures=len(failures) - len(later),
            later_failures=len(later),
            completed_after_restart=sum(r["completed"] for r in later),
            windows=sum(r["split"] == split for r in rows),
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project="GEAR_SONIC_PM01_EDU",
        group=os.getenv("PM01_GROUP"),
        name="SDK walking from intermediate reference states",
        dir=str(args.out.parent),
        mode="disabled" if args.no_wandb else "online",
    ) as run:
        write(
            args.out,
            dict(
                checkpoint_sha256=sha,
                manifest_sha256=inputs["data/manifest.json"],
                baseline_sha256=baselines,
                hz=50,
                window_frames=100,
                cases=rows,
                results=stats,
                independent_test_used=False,
                wandb=run.url,
            ),
        )
        for split, values in stats.items():
            run.summary.update({f"{split}/{name}": value for name, value in values.items()})
        if not args.no_wandb:
            run.save(str(args.out.resolve()), base_path=str(args.out.parent.resolve()), policy="now")


if __name__ == "__main__":
    main()
