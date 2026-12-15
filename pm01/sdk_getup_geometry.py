"""Build an outcome-blind, person-separated SDK get-up panel without matching action names."""

import argparse
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from pm01.paths import digest, read, write

PREVIOUS = frozenset(("A217", "A475", "A500", "A501", "A305", "LAFAN_subject4"))
REGIONS = ("elbow", "hip_or_torso", "shoulder", "chest", "knee")


def unused(catalog):
    splits = {}
    selected = {}
    for r in catalog:
        person = r["actor"]
        if splits.setdefault(person, r["split"]) != r["split"]:
            raise ValueError("Catalog assigns a person to more than one split")
        if r["split"] != "validation" or person in PREVIOUS or r["mirrored"] or not r["locally_available"]:
            continue
        path = Path(r["source"])
        if (path.is_absolute() or ".." in path.parts or path.stem != r["key"]
                or not path.name.endswith("__" + person + ".csv") or r["key"] in selected):
            raise ValueError("Invalid or duplicate catalog entry")
        selected[r["key"]] = r
    return selected


def inventory(catalog, bones, output):
    """Inspect the source pelvis track before spending time on constrained IK."""
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for r in unused(read(catalog)).values():
        path = (bones / r["source"]).resolve()
        if not path.is_relative_to(bones.resolve()):
            raise ValueError("Motion outside dataset")
        raw = path.read_bytes()
        header, *frames = raw.splitlines()
        if header.split(b",")[:4] != [b"Frame", b"root_translateX", b"root_translateY", b"root_translateZ"]:
            raise ValueError("Expected BONES root heights in centimetres")
        heights = [float(line.split(b",", 4)[3]) for line in frames]
        if not heights or len(heights) != r["declared_frames"] or not all(map(isfinite, heights)):
            raise ValueError("Invalid source height track")
        lowest = min(heights)
        tick = heights.index(lowest)
        rows.append(dict(key=r["key"], person=r["actor"], source=r["source"], cm=lowest, frame=tick,
                         future_max=max(heights[tick:tick + 421]), source_sha256=sha256(raw).hexdigest()))
    write(output, dict(catalog=digest(catalog), people=len({r["person"] for r in rows}),
                       reviewed=len(rows), prior=sorted(PREVIOUS), records=sorted(rows, key=lambda r: r["cm"]),
                       independent_test_used=False))


def candidates(source, scan):
    selected = unused(source)
    if (scan["independent_test_used"] or set(scan["prior"]) != PREVIOUS
            or len(scan["records"]) != len(selected) or {r["key"] for r in scan["records"]} != selected.keys()):
        raise ValueError("Incomplete or ineligible validation inventory")
    result = []
    for row in scan["records"]:
        r = selected[row["key"]]
        if (r["actor"], r["source"]) != (row["person"], row["source"]):
            raise ValueError("Source identity changed")
        # Broad G1 prefilter only. The PM01 geometric thresholds are unchanged.
        if row["cm"] <= 50 and row["future_max"] >= 60 and r["declared_frames"] >= 121:
            result.append((r, row["source_sha256"]))
    return sorted(result, key=lambda x: x[0]["key"])


def region(body):
    from pm01.lying_recovery_references import contact_group

    return "knee" if body.startswith("LINK_KNEE_PITCH_") else contact_group(body)


def build(catalog, bones, scan, output):
    from pm01.lying_recovery_references import convert_one

    report = read(scan)
    if output.exists() or report["catalog"] != digest(catalog):
        raise ValueError("Existing output or mismatched catalog")
    selected = candidates(read(catalog), report)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "panel"
        stage.mkdir()
        geometry, motions = {}, []
        for i, (r, expected) in enumerate(selected, 1):
            path = (bones / r["source"]).resolve()
            if not path.is_relative_to(bones.resolve()) or digest(path) != expected:
                raise ValueError("Motion changed after inventory")
            key, info, windows = convert_one((r, bones, stage, output, REGIONS), group_for_body=region)
            if info["source_sha256"] != expected:
                raise ValueError("Source changed during retargeting")
            geometry[key] = info
            # Each raw recording contributes at most one start. Prefer upper-body
            # proximity over a knee-only target, then take the earliest frame.
            if windows:
                motions.append(min(windows, key=lambda m: (m["target_support"] == "knee", m["frames"][0], m["key"])))
            print(i, len(selected), key, len(windows), flush=True)
        write(stage / "geometry.json", geometry)
        write(stage / "motions.json", dict(catalog=digest(catalog), inventory=digest(scan),
              geometry=digest(stage / "geometry.json"), reviewed=report["reviewed"], retargeted=len(selected),
              motions=motions, people=dict(Counter(m["subject"] for m in motions)), split="validation",
              independent_test_used=False))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "bones", "scan"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.output:
        inventory(args.catalog, args.bones, args.scan)
    else:
        build(**vars(args))
