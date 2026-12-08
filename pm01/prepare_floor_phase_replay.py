"""Add stationary reset frames between failed floor starts and repeatable later rises."""

import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import tempfile

from pm01.paths import digest, read, write


def phase_candidates(cases):
    by_frame = defaultdict(dict)
    for r in cases:
        k = (r["seed"], r["damping"], r["delay_ms"])
        rows = by_frame[r["start_frame"]]
        if k in rows or r["controller"] != "teacher":
            raise ValueError("Expected unique direct-teacher cases")
        loaded = r["floor_start"] and r["early_peak_nonfoot_weight_fraction"] >= 0.10
        rows[k] = loaded, loaded and r["strict_hold"]
    if 0 not in by_frame:
        raise ValueError("Missing original start")
    original = by_frame[0]
    seeds = {s for s, _, _ in original}
    expected = {(s, d, t) for s in seeds for d in ("sdk", "nominal") for t in (0, 20, 40)}
    if len(seeds) < 2 or any(set(rows) != expected for rows in by_frame.values()):
        raise ValueError("Each start requires the same damping, latency and perturbed reset panel")
    if not all(loaded for loaded, _ in original.values()) or any(held for _, held in original.values()):
        return []
    loaded_frames = []
    for frame, rows in sorted(by_frame.items()):
        if not all(loaded for loaded, _ in rows.values()):
            continue
        loaded_frames.append(frame)
        repeated = sum(all(any(rows[s, d, t][1] for d in ("sdk", "nominal")) for s in seeds) for t in (0, 20, 40))
        if repeated >= 2:
            return loaded_frames
    return []


def prepare(parent, reports, output, plans=None):
    training = {
        r["key"]: r["sha256"]
        for r in read(parent / "training-panel.json")["motions"]
        if r["group"] == "recording" and r["split"] == "train"
    }
    panels = {}
    for plan in plans or [parent / "training-panel.json"]:
        panels[digest(plan)] = {r["key"]: r["sha256"] for r in read(plan)["motions"] if r["split"] == "train"}
    model = digest(parent / "teacher/last.pt")
    grouped = defaultdict(list)
    for report_path in reports:
        report = read(report_path)
        if report["split"] != "train" or report["teacher"] != model or report["hold_ticks"] != 100:
            raise ValueError("Expected stationary training cases with the audited teacher and two-second hold")
        panel = panels.get(report["plan"])
        if panel is None:
            raise ValueError("Supply the motion plan that produced each phase sweep")
        for r in report["cases"]:
            if r["clip"] not in training or panel.get(r["clip"]) != training[r["clip"]]:
                raise ValueError("Expected original training recordings only")
            grouped[r["clip"]].append(r)
    if set(grouped) != set(training):
        raise ValueError("Missing training recordings in the phase sweep")
    new = {}
    for key, rows in grouped.items():
        phases = phase_candidates(rows)
        if phases:
            new[key] = phases
    if len(new) < 2:
        raise ValueError("Need repeatable supported suffixes from two training recordings")
    target = output.resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "prepared"
        (stage / "teacher").mkdir(parents=True)
        for name in ("assets", "sources"):
            (stage / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        shutil.copytree(parent / "data", stage / "data")
        for name in ("inputs.json", "contact.json", "daily.json", "training-panel.json"):
            shutil.copyfile(parent / name, stage / name)
        for name in ("train.yaml", "initial.pt"):
            shutil.copyfile(parent / "teacher" / name, stage / "teacher" / name)
        shutil.copyfile(stage / "teacher/initial.pt", stage / "teacher/last.pt")
        resets = read(parent / "floor_resets.json")
        if digest(stage / "data/train.pkl") != resets["source_manifest"]:
            raise ValueError("Training data differ from the reset specification")
        for key, phases in new.items():
            resets["phases"][key] = sorted(set(resets["phases"].get(key, [])) | set(phases))
        write(stage / "floor_resets.json", resets)
        write(
            stage / "supported_phases.json",
            dict(teacher=model, reports={str(p): digest(p) for p in reports}, measured_phases=new),
        )
        stage.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--reports", nargs="+", type=Path, required=True)
    p.add_argument("--plans", nargs="+", type=Path, help="Source manifests if the sweep used smaller panels")
    a = p.parse_args()
    prepare(a.parent, a.reports, a.output, a.plans)
