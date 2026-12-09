"""Add robot-verified ground-to-standing exercise recordings to a matched floor teacher."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import joblib
from omegaconf import OmegaConf

from pm01.lying_recovery_references import select
from pm01.lying_recovery_review import loaded_regions
from pm01.paths import digest, read, write
from pm01.prepare_floor_support_points import prepare as prepare_points


def choose_recordings(rows, cases, seeds):
    """Select one window per recording using only its measured initial ground load."""
    keys = {r["key"] for r in rows}
    paired = defaultdict(dict)
    for c in cases:
        condition = (c["seed"], c["damping"], c["delay_ms"], c["controller"])
        if (c["clip"] not in keys or condition in paired[c["clip"]]
                or c["start_frame"] != 0 or c["switch_tick"] is not None):
            raise ValueError("Invalid or duplicate paired start")
        paired[c["clip"]][condition] = loaded_regions(c)
    conditions = [(s, damp, delay) for s in seeds for damp in ("nominal", "sdk") for delay in (0, 20, 40)]
    expected = {(*c, actor) for c in conditions for actor in ("sonic", "teacher")}
    if (len(set(seeds)) < 2 or len(keys) != len(rows) or paired.keys() != keys
            or any(r.keys() != expected for r in paired.values())):
        raise ValueError("Missing matched starts, controllers or distinct seeds")
    by_source = defaultdict(list)
    for row in rows:
        trials = paired[row["key"]]
        region = row["target_support"]
        good = [c for c in conditions if all(region in trials[*c, a] for a in ("sonic", "teacher"))]
        if len(good) * 2 >= len(conditions) and {c[0] for c in good} == set(seeds):
            by_source[row["source"]].append(dict(**row, paired_loaded=len(good), paired_conditions=len(conditions)))
    return [min(windows, key=lambda r: (-r["paired_loaded"], r["frames"][0], r["key"]))
            for _, windows in sorted(by_source.items())]


def prepare(parent, inventory, panel, measurements, ordinary, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    prior = read(parent / "lying-training-panel.json")["motions"]
    old_keys = {r["key"] for r in prior}
    prior_people = {r["subject"] for r in prior}
    before = read(parent / "data/manifest.json")["clips"]
    sources = {r["source"] for r in before}
    library = joblib.load(parent / "data/train.pkl")
    resets = read(parent / "floor_resets.json")
    initial = parent / "teacher/initial.pt"
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    if (len(before) != len(library) or {r["key"] for r in before if r["split"] == "train"} != library.keys()
            or not old_keys <= library.keys() or resets["source_manifest"] != digest(parent / "data/train.pkl")
            or digest(initial) != read(parent / "decision.json")["source_actor_critic_adam_scheduler"]
            or cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.FadingPelvisSupportCallback"):
        raise ValueError("Expected a complete matched fading-support teacher")
    spec, report = read(panel), read(measurements)
    if (spec["inventory_sha256"] != digest(inventory) or spec.get("profile") != "floor-exercise-train"
            or spec["geometry_sha256"] != digest(panel.parent / "geometry.json")
            or report["plan"] != digest(panel) or report["teacher"] != digest(initial)
            or report["sonic"] != digest(ordinary) or report["split"] != "train"
            or report["start_frames"] != [0] or report["hold_ticks"] != 100):
        raise ValueError("Ground-contact measurements must match the training recordings and controllers")
    catalog = {r["key"]: r for r in select(read(inventory), "floor-exercise-train")}
    geometry = read(panel.parent / "geometry.json")
    for r in spec["motions"]:
        raw = catalog[r["original_key"]]
        proof = geometry[r["original_key"]]
        if (r["split"] != "train" or r["subject"] != raw["actor"] or r["source"] != raw["source"]
                or r["source_sha256"] != proof["source_sha256"] or not proof["geometry"][r["key"]]["accepted"]
                or r["family"] != "floor" or digest(r["path"]) != r["sha256"]):
            raise ValueError(f"Invalid exercise reference {r['key']}")
    selected = choose_recordings(spec["motions"], report["cases"], sorted({c["seed"] for c in report["cases"]}))
    selected = [r for r in selected if r["subject"] not in prior_people and r["source"] not in sources]
    counts = Counter(r["subject"] for r in selected)
    if len(counts) < 2:
        raise ValueError("Need upper-body support from at least two new training people")
    mass = sum(r["weight"] for r in before if r["key"] in old_keys)
    if abs(mass - 0.25) > 1e-6 or abs(sum(r["weight"] for r in before) - 1) > 1e-6:
        raise ValueError("The original floor pool must represent one quarter of the draws")
    rows = [{**r, "weight": r["weight"] / 2 if r["key"] in old_keys else r["weight"]} for r in before]
    contact = read(parent / "contact.json")
    daily = read(parent / "daily.json")
    for r in selected:
        k = r["key"]
        item = joblib.load(r["path"])
        if k in library or item["fps"] != 50 or len(item["dof"]) != r["frames"][1] - r["frames"][0]:
            raise ValueError(f"Unexpected training clip {k}")
        library[k] = item
        rows.append(dict(key=k, group=r["target_support"], split="train", subject=r["subject"], source=r["source"],
                         weight=mass / (2 * len(counts) * counts[r["subject"]])))
        resets["phases"][k] = [0]
        contact["family"][k] = 2
    daily["new_activities"] = sorted(set(daily["new_activities"]) | {r["key"] for r in selected})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        w = Path(tmp) / "trial"
        (w / "data").mkdir(parents=True)
        (w / "teacher").mkdir()
        for name in ("assets", "sources"):
            (w / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        for name in ("initial.pt", "last.pt"):
            shutil.copyfile(initial, w / "teacher" / name)
        shutil.copyfile(parent / "teacher/train.yaml", w / "teacher/train.yaml")
        joblib.dump(library, w / "data/train.pkl")
        resets["source_manifest"] = digest(w / "data/train.pkl")
        for name, value in (("data/manifest.json", dict(clips=rows)), ("floor_resets.json", resets),
                            ("contact.json", contact), ("daily.json", daily), ("exercise-panel.json", dict(motions=selected)),
                            ("lying-training-panel.json", dict(motions=prior + selected))):
            write(w / name, value)
        prepare_points(w / "lying-training-panel.json", w / "floor-support.npz", assets=w / "assets")
        base = read(parent / "decision.json")
        write(w / "decision.json", {**{k: base[k] for k in ("source_actor_critic_adam_scheduler", "parent_teacher",
                                                           "unexpanded_initial", "updates")},
                                    "source_geometry": digest(panel), "exercise_loads": digest(measurements),
                                    "exercise_people": dict(counts), "exercise_probability": mass / 2})
        w.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "inventory", "panel", "measurements", "ordinary", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
