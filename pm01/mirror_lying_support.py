"""Add reflected training windows with ground-supported shoulders or hips on both sides."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_start_probe import RestingFloorStart, load_floor_references
from pm01.mirror_floor_training import opposite_body, reflect
from pm01.modalities import load_actor
from pm01.multimotion_audit import MotionAudit
from pm01.paths import ASSETS, SDK, digest, read, write
from pm01.prepare_floor_support_points import prepare as prepare_points


class SupportProbe(RestingFloorStart):
    def errors(self, data, ref, t):
        values = super().errors(data, ref, t)
        loads = self.nonfoot_load(data)
        points = self.points[t]
        heights = data.xpos[self.body_ids, 2] + (data.xmat[self.body_ids, 6:9] * points).sum(1)
        for name, body, expected, z in zip(self.names_for_load, self.body_ids, self.active[t], heights, strict=True):
            if expected and abs(z) <= .015 and loads.get(body, 0.) >= .1 * self.weight_n:
                self.loaded[name] += 1
        return values


def measured_pairs(cases, key):
    """Require the corresponding body to bear load in both stationary initial states."""
    original = cases[key]
    mirrored = cases["mirror_" + key]
    if set(original) != set(mirrored) or len(original) < 2:
        raise ValueError("Expected the same perturbed starts on both versions")
    return sorted(name for name in ("LINK_HIP_ROLL_L", "LINK_HIP_ROLL_R",
                                     "LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R")
                  if all(original[s].get(name, 0) > 0 and mirrored[s].get(opposite_body(name), 0) > 0
                         for s in original))


@torch.inference_mode()
def check_loads(sdk, cfg, actor, rows, table):
    cases = {}
    refs = load_floor_references(cfg, rows)
    with np.load(table, allow_pickle=False) as z:
        names, keys = z["bodies"].tolist(), z["keys"].tolist()
        points, active = z["points"], z["active"]
    sdk.names_for_load = names
    sdk.body_ids = [sdk.m.body(n).id for n in names]
    for row in rows:
        key = row["key"]
        i = keys.index(key)
        sdk.points, sdk.active = points[i], active[i]
        trials = {}
        for seed in (0, 942031):
            sdk.seed, sdk.loaded = seed, Counter()
            simulate(sdk, cfg, actor, refs[key], 0)
            trials[seed] = dict(sdk.loaded)
        cases[key] = trials
    return cases


def prepare(parent, output):
    parent, output = parent.resolve(strict=True), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    files = ("data/train.pkl", "data/manifest.json", "floor_resets.json", "daily.json", "contact.json",
             "teacher/initial.pt", "teacher/train.yaml", "lying-training-panel.json", "floor-support.npz")
    hashes = {p: digest(parent / p) for p in files}
    resets = read(parent / "floor_resets.json")
    decision = read(parent / "decision.json")
    config = OmegaConf.load(parent / "teacher/train.yaml")
    if (resets["source_manifest"] != hashes["data/train.pkl"] or
            decision["source_actor_critic_adam_scheduler"] != hashes["teacher/initial.pt"] or
            config.manager_env.rewards.undesired_contacts.func != "pm01.floor_support_cost:reference_support_contacts"):
        raise ValueError("Expected a checked support-cost teacher, initial policy and reset library")
    library = joblib.load(parent / "data/train.pkl")
    catalog = read(parent / "data/manifest.json")["clips"]
    panel = read(parent / "lying-training-panel.json")["motions"]
    if ({r["key"] for r in catalog} != library.keys() or len(catalog) != len(library)
            or any(r["split"] != "train" or "mirror_of" in r for r in panel)):
        raise ValueError("Expected original training windows and a matching motion library")
    table_receipt = read(parent / "floor-support.json")
    if (table_receipt["table"] != hashes["floor-support.npz"] or
            table_receipt["panel"] != hashes["lying-training-panel.json"]):
        raise ValueError("Reference point table does not match the training panel")
    if digest(ASSETS / "pm01_edu.xml") != digest(parent / "assets/pm01_edu.xml"):
        raise ValueError("SDK reference builder and teacher must use the same EDU training model")
    entries = {r["key"]: r for r in catalog}
    for row in panel:
        key = row["key"]
        if (key not in entries or entries[key]["split"] != "train" or
                (entries[key]["source"], entries[key]["subject"]) != (row["source"], row["subject"]) or
                digest(row["path"]) != row["sha256"]):
            raise ValueError(f"Unverified training recording {key}")
        original = joblib.load(row["path"])
        if original.keys() != library[key].keys() or any(not np.array_equal(x, library[key][n]) for n, x in original.items()):
            raise ValueError(f"Library differs from the measured recording {key}")
    cfg = settings()
    sdk = SupportProbe(cfg)
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
                           ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    audit = MotionAudit(parent / "assets")
    order = [audit.model.joint(n).id - 1 for n in sdk.names]
    partners = [sdk.m.body(opposite_body(sdk.m.body(i).name)).id for i in range(1, sdk.m.nbody)]
    with np.load(parent / "floor-support.npz", allow_pickle=False) as table:
        keys = table["keys"].tolist()
        if keys != [r["key"] for r in panel]:
            raise ValueError("Reference point table and training panel differ")
        lateral = [i for i, b in enumerate(table["bodies"].tolist()) if b.startswith(("LINK_SHOULDER", "LINK_HIP"))]
        candidates = {key for key, mask in zip(keys, table["active"], strict=True) if mask[:, lateral].any()}
    torch.set_num_threads(1)
    actor = load_actor(parent / "teacher/initial.pt", student=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        out = tmp / "run"
        (out / "teacher").mkdir(parents=True)
        (out / "data/mirrors").mkdir(parents=True)
        for name in ("assets", "sources"):
            (out / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
        probes, mirrored, quality = [], {}, {}
        for row in panel:
            key = row["key"]
            if key not in candidates:
                continue
            mirror = "mirror_" + key
            if mirror in library or Path(mirror).name != mirror:
                raise ValueError(f"Invalid mirrored key {mirror}")
            item, quality[key] = reflect(library[key], sdk, audit, order, partners)
            if item is None:
                continue
            path = tmp / (mirror + ".pkl")
            joblib.dump(item, path)
            source = {k: value for k, value in row.items() if not k.startswith("paired_")}
            mirrored[key] = dict(source, key=mirror, path=str(path), sha256=digest(path), mirror_of=key)
            probes.extend((row, mirrored[key]))
        if not probes:
            raise ValueError("No geometrically valid reflected lateral supports")
        write(tmp / "pool.json", dict(motions=probes))
        prepare_points(tmp / "pool.json", tmp / "pool.npz", assets=parent / "assets")
        cases = check_loads(sdk, cfg, actor, probes, tmp / "pool.npz")
        paired = {key: bodies for key in mirrored if (bodies := measured_pairs(cases, key))}
        if len({mirrored[key]["subject"] for key in paired}) < 2:
            raise ValueError("Insufficient paired lateral floor loads across training people")
        daily, contact = read(parent / "daily.json"), read(parent / "contact.json")
        added, rows = [], []
        for entry in catalog:
            key = entry["key"]
            if key not in paired:
                rows.append(entry)
                continue
            row = mirrored[key]
            name = row["key"]
            path = out / "data/mirrors" / (name + ".pkl")
            shutil.copyfile(row["path"], path)
            library[name] = joblib.load(path)
            added.append(dict(row, path=str(path), original_loaded_bodies=paired[key]))
            rows.extend([dict(entry, weight=entry["weight"] / 2),
                         dict({k: value for k, value in entry.items() if not k.startswith("paired_")},
                              key=name, weight=entry["weight"] / 2, mirror_of=key)])
            resets["phases"][name] = list(resets["phases"][key])
            contact["family"][name] = contact["family"][key]
            daily["new_activities"].append(name)
        joblib.dump(library, out / "data/train.pkl")
        resets["source_manifest"] = digest(out / "data/train.pkl")
        write(out / "data/manifest.json", dict(clips=rows))
        write(out / "contact.json", contact)
        write(out / "daily.json", daily)
        write(out / "floor_resets.json", resets)
        plan = out / "lying-training-panel.json"
        write(plan, dict(motions=panel + added))
        prepare_points(plan, out / "floor-support.npz", assets=parent / "assets")
        for row in added:
            row["path"] = str(output / "data/mirrors" / Path(row["path"]).name)
        write(plan, dict(motions=panel + added))
        spec = read(out / "floor-support.json")
        spec["panel"] = digest(plan)
        write(out / "floor-support.json", spec)
        for name in ("train.yaml", "initial.pt"):
            shutil.copyfile(parent / "teacher" / name, out / "teacher" / name)
        shutil.copyfile(out / "teacher/initial.pt", out / "teacher/last.pt")
        write(out / "mirror-loads.json", dict(inputs=hashes, collision_checks=quality, loaded_body_frames=cases,
                                              paired=paired, independent_test_used=False))
        write(out / "decision.json", dict(source_actor_critic_adam_scheduler=hashes["teacher/initial.pt"],
                                          parent_teacher=decision["parent_teacher"], updates=decision["updates"],
                                          compared_support_table=hashes["floor-support.npz"], reflected=len(added)))
        out.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    prepare(args.parent, args.output)
