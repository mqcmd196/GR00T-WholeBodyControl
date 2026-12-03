"""Prepare an otherwise matched direct-teacher run with stationary starts on supported floor poses."""

import argparse
from pathlib import Path
import shutil
import tempfile

from omegaconf import OmegaConf

from pm01.paths import digest, read, write


def supported_phases(source, studies):
    original = source / "training-panel.json"
    windows = studies / "references/motions.json"
    phases = {}
    names = {r["key"]: r for r in read(original)["motions"]}
    if any(r["split"] != "train" or r["family"] != "floor" for r in names.values()):
        raise ValueError("The original reset panel must contain training floor motions only")
    candidates = {r["key"]: 0 for r in names.values()}
    scans = [r for r in read(windows)["motions"] if r["group"] == "recorded_floor"]
    if read(windows)["floor_plan_sha256"] != digest(original) or any(
        r["split"] != "train" or names[r["origin_key"]]["sha256"] != r["source_sha256"] for r in scans
    ):
        raise ValueError("Original training sources differ from the scanned windows")
    for stage, plan, steps in (
        ("original", original, candidates),
        ("window", windows, {r["key"]: r["frames"][0] for r in scans}),
    ):
        origin = {r["key"]: r["origin_key"] for r in scans} if stage == "window" else {k: k for k in names}
        paired = []
        for controller in ("sonic", "teacher"):
            result = read(studies / f"{stage}-{controller}.json")
            if (
                result["plan"] != digest(plan)
                or not result["stationary_initial_velocity"]
                or result["direct_teacher"] != (controller == "teacher")
            ):
                raise ValueError("The paired SDK reports do not match their training source or initial state")
            grouped = {}
            for row in result["cases"]:
                key = row["clip"]
                if key not in steps:
                    continue
                k = row["seed"], row["damping"], row["delay_ms"]
                group = grouped.setdefault(key, {})
                if row["split"] != "train" or k in group:
                    raise ValueError("Repeated condition or non-training data in reset selection")
                group[k] = row["floor_start"] and row["early_peak_nonfoot_weight_fraction"] >= 0.1
            paired.append(grouped)
        for key in steps:
            a, b = (groups[key] for groups in paired)
            seeds = {s for s, _, _ in a}
            expected = {(s, d, t) for s in seeds for d in ("nominal", "sdk") for t in (0, 20, 40)}
            if len(seeds) < 2 or a.keys() != expected or b.keys() != expected:
                raise ValueError(f"Incomplete support evidence for {key}")
            if all(a.values()) and all(b.values()):
                phases.setdefault(origin[key], set()).add(steps[key])
    if not phases:
        raise ValueError("No measured load-bearing floor phase")
    return {k: sorted(v) for k, v in sorted(phases.items())}


def prepare(source, studies, out):
    phases = supported_phases(source, studies)
    meta = read(source / "inputs.json")
    if digest(source / "data/train.pkl") != meta["train_sha256"] or not set(phases) <= set(
        read(source / "contact.json")["family"]
    ):
        raise ValueError("Floor reset phases and teacher data differ")
    cfg = OmegaConf.load(source / "teacher/train.yaml")
    if cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.ActivityCallback":
        raise ValueError("Expected the direct floor teacher's activity callback")
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.FloorStartCallback"
    out.mkdir()
    for name in ("assets", "sources"):
        (out / name).symlink_to((source / name).resolve(strict=True), target_is_directory=True)
    shutil.copytree(source / "data", out / "data")
    (out / "teacher").mkdir()
    for name in ("initial.pt", "last.pt"):
        shutil.copyfile(source / "teacher/initial.pt", out / "teacher" / name)
    for name in ("inputs.json", "daily.json", "contact.json", "training-panel.json"):
        shutil.copyfile(source / name, out / name)
    OmegaConf.save(cfg, out / "teacher/train.yaml")
    write(
        out / "floor_resets.json",
        dict(
            phases=phases,
            probability=0.5,
            source_manifest=meta["train_sha256"],
            condition="Both actors reached 10% body weight on non-foot contacts at every measured training start",
        ),
    )
    return phases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "studies", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    target = a.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        prepared = Path(folder) / "stage"
        prepare(a.source, a.studies, prepared)
        prepared.rename(target)
