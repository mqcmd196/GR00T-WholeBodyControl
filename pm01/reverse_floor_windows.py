"""Build training references by reversing measured standing-to-floor transitions at 50 Hz."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


def lowering_span(height, upright):
    """Return inclusive indices from a half-second of standing to the lowest eligible pose."""
    if len(height) < 30:
        return None
    standing = (height > 0.65) & (upright > 0.85)
    starts = np.flatnonzero(np.convolve(standing, np.ones(25), mode="valid") == 25)
    low = np.flatnonzero((height < 0.45) & (upright < 0.60))
    for end in low[np.argsort(height[low], kind="stable")]:
        # Allow at most four seconds from the last standing frame to the low pose.
        before = starts[(starts + 24 >= end - 200) & (starts + 24 <= end - 5)]
        if len(before):
            return int(before[-1]), int(end)
    return None


def prepare(library, catalog, output):
    entries = read(catalog)["clips"]
    training = {r["key"]: r for r in entries if r["split"] == "train"}
    forbidden = {r[k] for r in entries if r["split"] != "train" for k in ("source", "sha256")}
    data = joblib.load(library, mmap_mode="r")
    if len(training) != sum(r["split"] == "train" for r in entries) or set(data) != set(training):
        raise ValueError("Supply the complete, matching training library and catalog")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    geometry = MotionAudit()
    rows, checks, excluded_fps = [], {}, {}
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "references"
        bundle.mkdir()
        for name, item in data.items():
            row = training[name]
            if row["source"] in forbidden or row["sha256"] in forbidden or Path(name).name != name:
                raise ValueError(f"Invalid training source {name}")
            if item["fps"] != 50:
                excluded_fps[name] = float(item["fps"])
                continue
            q = item["root_rot"]
            span = lowering_span(item["root_trans_offset"][:, 2], 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2))
            if span is None:
                continue
            first, last = span
            clip = {
                k: item[k][first : last + 1][::-1].copy()
                for k in ("root_trans_offset", "root_rot", "dof", "pose_aa")
            }
            clip["fps"] = 50
            checks[name] = geometry.check(clip)
            if not checks[name]["accepted"]:
                continue
            key = "reverse_" + name
            file = bundle / (key + ".pkl")
            joblib.dump(clip, file)
            rows.append(
                dict(
                    key=key,
                    split="train",
                    family="floor",
                    origin_key=name,
                    source=row["source"],
                    subject=row["subject"],
                    source_sha256=row["sha256"],
                    frames=[last, first],
                    path=str(output.resolve() / file.name),
                    sha256=digest(file),
                )
            )
        write(bundle / "geometry.json", checks)
        write(
            bundle / "motions.json",
            dict(
                library=digest(library),
                catalog=digest(catalog),
                scanned=len(data) - len(excluded_fps),
                excluded_fps=excluded_fps,
                motions=rows,
            ),
        )
        bundle.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "catalog", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.library, args.catalog, args.output)
