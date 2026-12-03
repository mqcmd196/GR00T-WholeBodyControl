"""Prepare a matched floor-teacher run with sagittally mirrored training examples."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import tempfile

import joblib
import mujoco
import numpy as np

from pm01.contact_projection import project
from pm01.directional_commands import mirror_stride
from pm01.evaluate import SDKWalk, settings
from pm01.multimotion_audit import MotionAudit
from pm01.native_references import convert
from pm01.paths import digest, read, write


def opposite_body(name):
    if name.endswith("_L"):
        return name[:-2] + "_R"
    if name.endswith("_R"):
        return name[:-2] + "_L"
    return name


def reflect(item, sdk, geometry, order, partners):
    if item["fps"] != 50:
        raise ValueError("Expected a 50 Hz floor motion")
    pose = np.c_[item["root_trans_offset"], item["root_rot"], item["dof"][:, order]]
    mirrored = mirror_stride(pose, sdk)
    if not np.allclose(mirror_stride(mirrored, sdk), pose, atol=1e-7, rtol=0):
        raise ValueError("Mirroring twice must recover the training motion")
    full = np.zeros((len(mirrored), sdk.m.nq))
    full[:, :7] = mirrored[:, :7]
    full[:, sdk.q] = mirrored[:, 7:]
    a, b = mujoco.MjData(sdk.m), mujoco.MjData(sdk.m)
    errors = []
    for f in range(0, len(full), 5):
        a.qpos[:7], a.qpos[sdk.q] = pose[f, :7], pose[f, 7:]
        b.qpos[:] = full[f]
        mujoco.mj_kinematics(sdk.m, a)
        mujoco.mj_kinematics(sdk.m, b)
        errors.append(np.linalg.norm(a.xpos[partners] * [1, -1, 1] - b.xpos[1:], axis=1).max())
    error = float(max(errors))
    evidence = dict(world_mirror_fk_max_m=error, accepted=False)
    if error > 0.003:
        return None, evidence
    motion, evidence["conversion"] = convert(full, sdk.m, False, geometry=geometry)
    quality = evidence["raw"] = geometry.check(motion)
    if not quality["accepted"]:
        motion, evidence["projection"] = project(motion, geometry)
        quality = evidence["projection"]["geometry"]
    evidence["accepted"] = bool(quality["accepted"])
    return (motion if quality["accepted"] else None), evidence


def prepare(parent, out):
    meta = read(parent / "inputs.json")
    data_path = parent / "data/train.pkl"
    if digest(data_path) != meta["train_sha256"]:
        raise ValueError("Floor library has changed since preparation")
    data = joblib.load(data_path)
    rows = read(parent / "data/manifest.json")["clips"]
    contact, daily = (read(parent / name) for name in ("contact.json", "daily.json"))
    original_keys = {r["key"] for r in rows}
    floor_keys = set(contact["family"])
    if (
        len(original_keys) != len(rows)
        or original_keys != set(data)
        or not floor_keys <= original_keys
        or floor_keys != set(daily["new_activities"])
        or set(contact["family"].values()) != {2}
        or any(r["split"] != "train" or "mirror_of" in r for r in rows)
    ):
        raise ValueError("Expected the original training-only floor teacher and matching activity groups")
    sdk, audit = SDKWalk(settings()), MotionAudit()
    names = [audit.model.joint(i + 1).name for i in range(24)]
    order = [names.index(n) for n in sdk.names]
    partners = [sdk.m.body(opposite_body(sdk.m.body(i).name)).id for i in range(1, sdk.m.nbody)]
    diagnostics, expanded = {}, []
    for row in rows:
        key = row["key"]
        expanded.append(row)
        if key not in floor_keys:
            continue
        motion, diagnostics[key] = reflect(data[key], sdk, audit, order, partners)
        if motion is None:
            continue
        mirror = "mirror_" + key
        if mirror in data:
            raise ValueError(f"Duplicate mirror name {mirror}")
        data[mirror] = motion
        row["weight"] *= 0.5
        expanded.append(dict(row, key=mirror, mirror_of=key))
        meta["sources"][mirror] = {**meta["sources"][key], "mirror_of": key, "mirror_geometry": True}
        contact["family"][mirror] = 2
        daily["new_activities"].append(mirror)
    added = [r for r in expanded if "mirror_of" in r]
    if not added or not np.isclose(sum(r["weight"] for r in expanded), 1.0):
        raise ValueError("Expected at least one valid reflection and normalized training weights")
    for name in ("data", "teacher"):
        (out / name).mkdir()
    for name in ("assets", "sources"):
        (out / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
    for name in ("train.yaml", "initial.pt"):
        shutil.copyfile(parent / "teacher" / name, out / "teacher" / name)
    shutil.copyfile(out / "teacher/initial.pt", out / "teacher/last.pt")
    joblib.dump(data, out / "data/train.pkl")
    write(out / "data/manifest.json", dict(clips=expanded))
    write(out / "contact.json", contact)
    write(out / "daily.json", daily)
    mass = sum(r["weight"] for r in added)
    meta.update(
        train_sha256=digest(out / "data/train.pkl"),
        original_floor_inputs=digest(parent / "inputs.json"),
        groups=dict(Counter(r["group"] for r in expanded)),
        mirrored_probability=mass,
    )
    write(out / "inputs.json", meta)
    write(
        out / "preflight.json",
        dict(accepted=len(added), clips=len(floor_keys), probability=mass, diagnostics=diagnostics),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-work", required=True, type=Path, help="A prepared floor-teacher stage")
    parser.add_argument(
        "--output", required=True, type=Path, help="New work directory for the mirrored comparison"
    )
    args = parser.parse_args()
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".floor-mirror-") as tmp:
        prepared = Path(tmp) / "prepared"
        prepared.mkdir()
        prepare(args.source_work.resolve(strict=True), prepared)
        prepared.rename(target)
