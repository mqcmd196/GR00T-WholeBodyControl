"""Add physically supported lying-to-standing references to a stationary PM01 teacher run."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
from omegaconf import OmegaConf
import torch

from pm01.lying_recovery_references import contact_group, select
from pm01.lying_recovery_review import loaded_regions
from pm01.paths import digest, read, write


def matching_support(panel, report, inventory, teacher, ordinary, *, expand_recordings=False):
    if (report["split"] != "train" or report["teacher"] != digest(teacher) or report["sonic"] != digest(ordinary)
            or report["plan"] != digest(panel) or report["start_frames"] != [0] or report["hold_ticks"] != 100):
        raise ValueError("Expected a paired stationary training evaluation at frame zero")
    spec = read(panel)
    if spec["inventory_sha256"] != digest(inventory):
        raise ValueError("Source inventory differs from reference preparation")
    catalog = {r["key"]: r for r in select(read(inventory)) if r["split"] == "train"}
    motions = {r["key"]: r for r in spec["motions"] if r["split"] == "train"}
    records = defaultdict(dict)
    regions = defaultdict(dict)
    for row in report["cases"]:
        clip = row["clip"]
        if clip not in motions or row["start_frame"] != 0 or row["switch_tick"] is not None:
            raise ValueError("Unexpected trial or controller handoff")
        condition = (row["seed"], row["damping"], row["delay_ms"], row["controller"])
        if condition in records[clip]:
            raise ValueError(f"Duplicate SDK condition for {clip}")
        loads = row["early_peak_nonfoot_load_n"]
        group = contact_group(max(loads, key=loads.get)) if loads else None
        records[clip][condition] = (row["floor_start"] and row["early_peak_nonfoot_weight_fraction"] >= 0.10
                                    and motions[clip]["target_support"] == group)
        if expand_recordings:
            regions[clip][condition] = loaded_regions(row)
    seeds = {case[0] for cases in records.values() for case in cases}
    conditions = [(s, d, t) for s in seeds for d in ("sdk", "nominal") for t in (0, 20, 40)]
    expected = {(*c, controller) for c in conditions for controller in ("teacher", "sonic")}
    if len(seeds) < 2 or records.keys() != motions.keys() or any(v.keys() != expected for v in records.values()):
        raise ValueError("Expected complete paired trials from at least two starting states")
    best = {}
    for key, row in motions.items():
        raw = catalog[row["original_key"]]
        if row["source"] != raw["source"] or row["subject"] != raw["actor"] or digest(row["path"]) != row["sha256"]:
            raise ValueError(f"Invalid training source for {key}")
        cases = records[key]
        count = sum(cases[*c, "teacher"] and cases[*c, "sonic"] for c in conditions)
        if 2 * count < len(conditions):
            continue
        # Coincident windows can have two geometrically nearby body parts.
        # Only one copy of an identical source interval enters the training mixture.
        span = (row["source"], *row["frames"])
        candidate = {**row, "paired_loaded": count, "paired_conditions": len(conditions)}
        if span not in best or (count, key) > (best[span]["paired_loaded"], best[span]["key"]):
            best[span] = candidate
    chosen = list(best.values())
    if expand_recordings:
        represented = {r["source"] for r in chosen}
        by_take = defaultdict(list)
        for key, row in motions.items():
            if row["source"] in represented:
                continue
            common = [regions[key][*c, "teacher"].keys() & regions[key][*c, "sonic"].keys()
                      for c in conditions]
            count = sum(bool(groups) for groups in common)
            if 2 * count >= len(conditions):
                hits = Counter(group for groups in common for group in groups)
                by_take[row["source"]].append(dict(
                    **row, paired_loaded=count, paired_conditions=len(conditions),
                    paired_regions=dict(sorted(hits.items())),
                ))
        for candidates in by_take.values():
            chosen.append(min(candidates, key=lambda r: (-r["paired_loaded"], r["frames"][0], r["key"])))
    return sorted(chosen, key=lambda r: r["key"])


def configure_support_contacts(cfg):
    term = cfg.manager_env.rewards.undesired_contacts
    if term.func != "gear_sonic.envs.manager_env.mdp:undesired_contacts" or term.weight >= 0:
        raise ValueError("Expected the standard undesired contact cost")
    term.func = "pm01.floor_support_cost:reference_support_contacts"
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.FloorSupportCallback"


def prepare(args, *, expand_recordings=False, match_support_contacts=False):
    target = args.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    if args.updates < 1:
        raise ValueError("Expected a positive update count")
    parent = args.parent.resolve()
    before = read(parent / "data/manifest.json")["clips"]
    lib = joblib.load(parent / "data/train.pkl")
    resets = read(parent / "floor_resets.json")
    if ({r["key"] for r in before if r["split"] == "train"} != lib.keys() or len(before) != len(lib)
            or resets["source_manifest"] != digest(parent / "data/train.pkl")):
        raise ValueError("Parent training references and stationary reset plan differ")
    new = matching_support(args.panel, read(args.measurements), args.inventory, args.teacher, args.ordinary,
                           expand_recordings=expand_recordings)
    people = {r["subject"] for r in new}
    if len(people) < 2:
        raise ValueError("Need measured upper-body support from two training people")
    prior_sources = {r["source"] for r in before}
    takes = defaultdict(set)
    counts = Counter(r["source"] for r in new)
    for row in new:
        takes[row["subject"]].add(row["source"])
    # Reserve one quarter for the new sources. Balance people, recordings and
    # windows in that order. Preserve relative probabilities in the original pool.
    if abs(sum(r["weight"] for r in before) - 1) > 1e-6:
        raise ValueError("Original motion probabilities must sum to one")
    rows = [{**r, "weight": r["weight"] * 0.75} for r in before]
    contact = read(parent / "contact.json")
    daily = read(parent / "daily.json")
    for r in new:
        k = r["key"]
        if k in lib or r["source"] in prior_sources:
            raise ValueError(f"Recording already present in parent training pool: {k}")
        motion = joblib.load(r["path"])
        if motion["fps"] != 50 or len(motion["dof"]) != r["frames"][1] - r["frames"][0]:
            raise ValueError(f"Unexpected reference timing for {k}")
        lib[k] = motion
        weight = 0.25 / (len(people) * len(takes[r["subject"]]) * counts[r["source"]])
        entry = dict(key=k, source=r["source"], subject=r["subject"], split="train",
                     group=r["target_support"], weight=weight)
        if "paired_regions" in r:
            entry["paired_regions"] = r["paired_regions"]
        rows.append(entry)
        resets["phases"][k] = [0]
        contact["family"][k] = 2
    if abs(sum(r["weight"] for r in rows) - 1) > 1e-6:
        raise ValueError("Extended training weights must sum to one")
    daily["new_activities"] = sorted(set(daily["new_activities"]) | {r["key"] for r in new})
    ck = torch.load(args.teacher, weights_only=True, mmap=True, map_location="cpu")
    if not {"optimizer", "scheduler", "policy", "critic", "updates"} <= ck.keys() or ck["updates"] < 1:
        raise ValueError("Expected a trained teacher with optimizer and scheduler")
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    if (cfg.algo.config.actor.backbone._target_ != "pm01.direct_teacher.DirectTeacher"
            or cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.FloorStartCallback"):
        raise ValueError("Expected the direct teacher and stationary floor reset callback")
    cfg.algo.config.num_learning_iterations = args.updates
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "stage"
        (out / "data").mkdir(parents=True)
        (out / "teacher").mkdir()
        for name in ("assets", "sources"):
            (out / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        joblib.dump(lib, out / "data/train.pkl")
        resets["source_manifest"] = digest(out / "data/train.pkl")
        resets["condition"] = "Existing stationary phases plus frame zero on paired upper-body-supported new recordings"
        write(out / "data/manifest.json", dict(clips=rows))
        write(out / "floor_resets.json", resets)
        write(out / "contact.json", contact)
        write(out / "daily.json", daily)
        write(out / "lying-training-panel.json", dict(motions=new))
        if match_support_contacts:
            from pm01.prepare_floor_support_points import prepare as prepare_points

            configure_support_contacts(cfg)
            prepare_points(out / "lying-training-panel.json", out / "floor-support.npz",
                           assets=(out / "assets").resolve())
        OmegaConf.save(cfg, out / "teacher/train.yaml")
        torch.save({**ck, "updates": 0}, out / "teacher/initial.pt")
        copyfile(out / "teacher/initial.pt", out / "teacher/last.pt")
        write(out / "decision.json", dict(source_actor_critic_adam_scheduler=digest(out / "teacher/initial.pt"),
                                         parent_teacher=digest(args.teacher), parent_update=ck["updates"],
                                         training_panel=digest(args.panel), training_measurements=digest(args.measurements),
                                         training_sources=len(counts), training_people=len(people),
                                         extra_windows=len(new), new_sampling_mass=0.25, updates=args.updates,
                                         match_support_contacts=match_support_contacts,
                                         expanded_recordings=sum("paired_regions" in r for r in new)))
        out.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "inventory", "panel", "measurements", "ordinary", "teacher", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--updates", type=int, default=2400)
    p.add_argument("--expand-recordings", action="store_true",
                   help="Add one measured window per previously unrepresented recording when both "
                        "controllers load a common upper-body region in at least half of matched trials")
    p.add_argument("--match-support-contacts", action="store_true",
                   help="Account for loaded upper-body support near the scheduled floor contact")
    args = p.parse_args()
    prepare(args, expand_recordings=args.expand_recordings, match_support_contacts=args.match_support_contacts)
