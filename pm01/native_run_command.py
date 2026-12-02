"""Generate an open-loop PM01 straight running reference with the complete SONIC preview."""

from pathlib import Path
import tempfile

import numpy as np


class RejectedRunningReference(ValueError):
    """The native source fell or its geometry failed the existing motion checks."""


def generate(sdk_path, gait, prior, seed, seconds=10.0):
    from pm01 import native_references, native_speed

    if not np.isfinite(seconds) or seconds < 9 or seconds > 60:
        raise ValueError("Straight running supports scored intervals from 9 to 60 seconds")
    steps = round(50 * seconds)
    if not np.isclose(steps / 50, seconds):
        raise ValueError("Running duration must be aligned to 50 Hz")
    native_references.initialize(sdk_path, gait, prior)
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "trace.npy"
        teacher = native_speed.teacher
        teacher.measure(
            (seed, 20, "sdk", True, 1.3, 0.12),
            compensate=True,
            ticks=2 * (steps + 45),
            trajectory=output,
        )
        poses = np.load(output, allow_pickle=False)
    if len(poses) != steps + 46:
        raise RejectedRunningReference(f"Native reference stopped at {(len(poses) - 1) / 50:.2f} s")
    item, _ = native_references.convert(poses, teacher.model, True)
    geometry = native_references.audit.check(item)
    if not geometry["accepted"]:
        raise RejectedRunningReference(
            f"Native running reference failed geometry checks: {geometry}"
        )
    return item, geometry, steps


def save_reference(output, item, sdk_path, prior, seed, geometry):
    import json
    from pm01.paths import digest

    source = dict(
        format="pm01-native-straight-run-v1",
        command_mps=2.2,
        reference_seed=seed,
        prior_sha256=digest(prior),
        sdk_sha256=digest(sdk_path / "assets/resource/pm01_edu.xml"),
        geometry=geometry,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **item, metadata=json.dumps(source))
    tmp.replace(output)


def load_reference(path, sdk_path, seconds):
    import json
    from pm01.paths import digest

    with np.load(path, allow_pickle=False) as packed:
        meta = json.loads(str(packed["metadata"]))
        item = {k: packed[k] for k in ("root_trans_offset", "root_rot", "pose_aa", "dof")}
        item["fps"] = int(packed["fps"])
    frames = len(item["dof"])
    steps = int(round(50 * seconds))
    shapes = dict(
        root_trans_offset=(frames, 3),
        root_rot=(frames, 4),
        pose_aa=(frames, 25, 3),
        dof=(frames, 24),
    )
    if (
        meta["format"] != "pm01-native-straight-run-v1"
        or meta["command_mps"] != 2.2
        or not meta["geometry"]["accepted"]
        or meta["sdk_sha256"] != digest(sdk_path / "assets/resource/pm01_edu.xml")
    ):
        raise ValueError("Incompatible native straight running reference")
    if any(item[k].shape != shape or not np.isfinite(item[k]).all() for k, shape in shapes.items()):
        raise ValueError("Invalid running reference arrays")
    if not np.allclose(np.linalg.norm(item["root_rot"], axis=1), 1, atol=1e-4):
        raise ValueError("Invalid running reference root rotation")
    if (
        item["fps"] != 50
        or seconds < 9
        or not np.isclose(steps / 50, seconds)
        or steps + 46 > frames
    ):
        raise ValueError("Packed reference cannot provide this duration plus the full preview")
    return item, meta, steps


if __name__ == "__main__":
    import argparse
    from pm01.paths import SDK, digest, write

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gait", "prior", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=201000)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument(
        "--status",
        type=Path,
        help="Record physically rejected sources and continue a broader training run",
    )
    args = parser.parse_args()
    try:
        motion, geometry, _ = generate(SDK, args.gait, args.prior, args.seed, args.seconds)
    except RejectedRunningReference as exc:
        if not args.status:
            raise
        write(args.status, dict(accepted=False, prior_sha256=digest(args.prior), reason=str(exc)))
    else:
        save_reference(args.output, motion, SDK, args.prior, args.seed, geometry)
        if args.status:
            write(
                args.status,
                dict(
                    accepted=True,
                    prior_sha256=digest(args.prior),
                    reference_sha256=digest(args.output),
                ),
            )
