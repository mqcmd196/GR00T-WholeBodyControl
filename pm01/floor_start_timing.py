"""Prepare 50 Hz recovery references with a smooth start at rest."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


def ramp_from_rest(item, axes):
    n = len(item["dof"])
    ramp_ticks = 50
    if n <= ramp_ticks or item["fps"] != 50:
        raise ValueError("Expected at least one second of recovery data at 50 Hz")
    t = np.arange(n + ramp_ticks // 2)
    source = np.where(t < ramp_ticks, t**2 / (2 * ramp_ticks), t - ramp_ticks / 2)
    assert source[0] == 0 and source[-1] == n - 1
    i = source.astype(int)
    j = np.minimum(i + 1, n - 1)
    w = (source - i)[:, None]

    def linear(a):
        return ((1 - w) * a[i] + w * a[j]).astype("f")

    root = linear(item["root_trans_offset"])
    q = linear(item["dof"])
    r = Slerp(np.arange(n), Rotation.from_quat(item["root_rot"], scalar_first=True))(source)
    pose = np.concatenate((r.as_rotvec()[:, None], q[:, :, None] * axes), 1).astype("f")
    return dict(
        fps=50, root_trans_offset=root, root_rot=r.as_quat(scalar_first=True).astype("f"), dof=q, pose_aa=pose
    )


def prepare(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    geometry = MotionAudit()
    accepted, checks = [], []
    for row in read(plan)["motions"]:
        key, path = row["key"], Path(row["path"])
        if (
            row["family"] != "floor"
            or row["split"] not in ("train", "validation")
            or row["sha256"] != digest(path)
        ):
            raise ValueError(f"Unverified recovery reference {key}")
        item = joblib.load(path)
        original = item if "fps" in item else item[key]
        candidate = ramp_from_rest(original, geometry.model.jnt_axis[1:])
        valid = geometry.check(candidate)
        checks.append(
            dict(
                key=key,
                split=row["split"],
                before_frames=len(original["dof"]),
                after_frames=len(candidate["dof"]),
                quality=valid,
                original_sha256=row["sha256"],
            )
        )
        if valid["accepted"]:
            dest = output / (key + ".pkl")
            joblib.dump(candidate, dest)
            accepted.append(dict(row, path=str(dest.resolve()), sha256=digest(dest)))
    write(output / "geometry.json", checks)
    write(output / "motions.json", dict(parent=digest(plan), motions=accepted))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    prepare(a.plan, a.output)
