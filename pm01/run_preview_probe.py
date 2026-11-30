"""Compare clamped and continuing running previews with identical scored PM01 motions."""

import argparse
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import torch


def run(args):
    from omegaconf import OmegaConf
    import wandb
    from pm01 import native_references, native_speed
    from pm01.direct_teacher_observations import root_trajectory_features
    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.modalities import load_actor
    from pm01.paths import SDK, digest, read, write

    torch.set_num_threads(1)
    bank = read(args.bank / "bank.json")
    weights = args.teacher / "selected.npy"
    library = args.bank / f"{args.split}.pkl"
    if digest(weights) != bank["teacher"] or digest(library) != bank[f"{args.split}_sha256"]:
        raise ValueError("Teacher or motion library differs from the reference bank")
    native_references.initialize(SDK, args.gait, weights)
    originals = joblib.load(library)
    cfg = settings()
    sdk = SDKWalk(cfg)
    actor = load_actor(args.policy)
    kd = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    keys = sorted(originals)
    if args.split == "train":
        keys = [
            k
            for k in keys
            if bank["cases"][k]["damping"] == "sdk" and bank["cases"][k]["delay_ms"] == 20
        ][:2]
    if len({bank["cases"][k]["seed"] for k in keys}) < 2:
        raise ValueError("Two distinct reference seeds are required")
    if any(bank["cases"][k]["split"] != args.split for k in keys):
        raise ValueError("Reference split differs from the motion library")
    results = []
    source = {}
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        folder = Path(tmp)
        for key in keys:
            src = bank["cases"][key]
            n = len(originals[key]["dof"])
            path = folder / "gait.npy"
            native_speed.teacher.measure(
                (src["seed"], src["delay_ms"], src["damping"], True, 1.3, 0.12),
                ticks=2 * (n - 1 + 45),
                compensate=True,
                trajectory=path,
            )
            poses = np.load(path)
            item, _ = native_references.convert(poses, native_speed.teacher.model, True)
            source[key] = dict(frames=len(poses), scored_ticks=n)
            if len(poses) < n + 45:
                continue
            # Extending the trace can propagate mesh-clearance corrections backward.
            # Verify the original conversion first, then preserve its entire scored prefix.
            original, _ = native_references.convert(poses[:n], native_speed.teacher.model, True)
            prefix_errors = {
                field: float(np.max(np.abs(original[field] - originals[key][field])))
                for field in ("root_trans_offset", "root_rot", "dof")
            }
            source[key]["prefix_max_abs_error"] = prefix_errors
            if max(prefix_errors.values()) > 1e-6:
                raise ValueError(
                    f"Regenerated source differs before the preview boundary: {prefix_errors}"
                )
            source[key]["extension_height_change_before_splice_m"] = float(
                np.max(
                    np.abs(item["root_trans_offset"][:n, 2] - original["root_trans_offset"][:, 2])
                )
            )
            for field in ("root_trans_offset", "root_rot", "dof", "pose_aa"):
                item[field][:n] = originals[key][field]
            geometry = native_references.audit.check(item)
            source[key]["geometry"] = geometry
            if not geometry["accepted"]:
                continue
            clamped = build_references(cfg, folder, {key: originals[key]})[key]
            full = build_references(cfg, folder, {key: item})[key]
            if len(full["future"]) < n + 45:
                raise ValueError("Converted reference lacks the requested lookahead")
            # Preserve endpoint derivatives and current-frame scoring targets exactly.
            for field in clamped.keys() - {"future", "root_features"}:
                full[field][:n] = clamped[field]
            indices = full["future"]
            full["root_features"] = (
                root_trajectory_features(
                    torch.from_numpy(full["root_pos_w"])[indices],
                    torch.from_numpy(full["root_quat_w"])[indices],
                )
                .flatten(1)
                .numpy()
            )
            for label, ref in (("clamped", clamped), ("continuing", full)):
                for profile, damping in (("nominal", kd), ("sdk", kd.clip(*clamp))):
                    sdk.kd = damping
                    for delay in (0, 20, 40):
                        result = simulate(sdk, cfg, actor, ref, delay // 20, steps=n)
                        vx = np.asarray(result.pop("velocity_xy_m_s"))[150:450, 0]
                        median, decile = (
                            np.quantile(vx, [0.5, 0.1]) if len(vx) == 300 else (None, None)
                        )
                        results.append(
                            dict(
                                key=key,
                                preview=label,
                                damping=profile,
                                delay_ms=delay,
                                median_mps=median,
                                p10_mps=decile,
                                **result,
                                passed=bool(
                                    result["completed"]
                                    and median is not None
                                    and median >= 2
                                    and decile >= 1.7
                                ),
                            )
                        )
    with wandb.init(
        project=args.project,
        group=os.getenv("PM01_GROUP"),
        name=f"SONIC running preview boundary on {args.split} motions",
        dir=str(args.out.parent),
        mode="disabled" if args.no_wandb else "online",
    ) as wb:
        write(
            args.out,
            dict(
                source=source,
                model=digest(args.policy),
                teacher=bank["teacher"],
                split=args.split,
                library_sha256=bank[f"{args.split}_sha256"],
                expected_cases_per_preview=6 * len(keys),
                cases=results,
                wandb=wb.url,
            ),
        )
        if not args.no_wandb:
            for label in ("clamped", "continuing"):
                group = [r for r in results if r["preview"] == label]
                wb.summary.update(
                    {
                        f"{label}/cases": len(group),
                        f"{label}/completed": sum(r["completed"] for r in group),
                        f"{label}/passed": sum(r["passed"] for r in group),
                    }
                )
            wb.save(str(args.out.resolve()), base_path=str(args.out.parent.resolve()), policy="now")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "bank", "teacher", "gait", "policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "validation"),
        default="train",
        help="Probe two matched training starts, or all references in the validation library",
    )
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
