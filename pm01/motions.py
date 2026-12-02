"""Rebuild named, subject-disjoint 50 Hz reference libraries from the original recordings."""

import csv
from functools import cache
from concurrent.futures import ProcessPoolExecutor
import sys
import zipfile
import xml.etree.ElementTree as ET

import joblib
import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pm01.bones_retarget import Retargeter, load_csv
from pm01.multimotion_audit import MotionAudit
from pm01.paths import ASSETS, CONFIG, DATA, GMR, PACKAGE, digest, read, write
from pm01.retarget_limits import RecoveringCollisionLimit


def motion_item(q, m, fps):
    angles = Rotation.from_quat(q[:, 3:7], scalar_first=True).as_rotvec()
    axes = np.concatenate((angles[:, None], q[:, 7:, None] * m.jnt_axis[1:]), axis=1)
    return dict(
        root_trans_offset=q[:, :3].astype("f"),
        root_rot=q[:, 3:7].astype("f"),
        dof=q[:, 7:].astype("f"),
        pose_aa=axes.astype("f"),
        fps=fps,
    )


def lafan_driver(height, constrained, floor=False):
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import ROBOT_XML_DICT, IK_CONFIG_DICT

    ROBOT_XML_DICT["engineai_pm01"] = DATA / "floor.xml" if constrained else ASSETS / "pm01_edu.xml"
    IK_CONFIG_DICT["bvh_lafan1"]["engineai_pm01"] = CONFIG / "lafan_edu.json"

    class FloorIK(GeneralMotionRetargeting):
        def setup_retarget_configuration(self):
            for hand in ("LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R"):
                self.ik_match_table2[hand][1] = 50
            super().setup_retarget_configuration()

    cls = FloorIK if floor else GeneralMotionRetargeting
    g = cls("bvh_lafan1", "engineai_pm01", actual_human_height=height, verbose=False)
    if constrained:
        m = g.model
        mid = m.jnt_range[1:].mean(axis=1, keepdims=True)
        m.jnt_range[1:] = mid + 0.9 * (m.jnt_range[1:] - mid)
        geoms = [i for i in range(m.ngeom) if m.geom_contype[i] and m.geom_bodyid[i]]
        g.ik_limits = [
            mink.ConfigurationLimit(m),
            RecoveringCollisionLimit(
                m,
                [(geoms, geoms)],
                gain=0.85,
                minimum_distance_from_collisions=0.002,
                collision_detection_distance=0.04,
            ),
            RecoveringCollisionLimit(
                m,
                [(geoms, [m.geom("retarget_floor").id])],
                gain=0.85,
                minimum_distance_from_collisions=0.001,
                collision_detection_distance=0.04,
            ),
        ]
    return g


def solve_frames(driver, frames, warmup):
    m = driver.model
    result = []
    for idx, frame in enumerate(frames):
        q = driver.retarget(frame).copy()
        for _ in range(20):
            mujoco.mj_forward(m, driver.configuration.data)
            if min([c.dist for c in driver.configuration.data.contact] + [0.0]) >= -1e-4:
                break
            vel = mink.solve_ik(
                driver.configuration,
                driver.tasks2,
                m.opt.timestep,
                driver.solver,
                damping=driver.damping,
                limits=driver.ik_limits,
            )
            driver.configuration.integrate_inplace(vel, m.opt.timestep)
            q = driver.configuration.q.copy()
        if idx >= warmup:
            result.append(q)
    return np.asarray(result)


def lafan_clip(record, *, align_walk_start=False, prioritize_pelvis=False):
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    frames, height = load_bvh_file(str(DATA / "raw" / record["source"]))
    first = int(record["start_frame"])
    legacy = not any(tag in record["key"] for tag in ("_rep", "_floor50_", "_extra", "_scale"))
    g = lafan_driver(height, True, "_floor50_" in record["key"])
    if prioritize_pelvis:
        # A one-radian base rotation moves a point 0.5 m away by about half a metre.
        # Express that displacement with the same position cost as the ankles in the final solve.
        ankle_cost = g.ik_match_table2["LINK_ANKLE_ROLL_L"][1]
        g.human_body_to_task2[g.human_root_name].set_orientation_cost(0.5 * ankle_cost)
    initial = np.load(DATA / "initial.npy")
    if align_walk_start:
        # Translate and yaw the nominal seed on the ground plane; preserve its contact posture.
        first_target = frames[0] if legacy else frames[first - 30]
        g.update_targets(dict(first_target))
        target_pos, target_quat = g.scaled_human_data[g.human_root_name]
        initial[:2] = target_pos[:2]
        seed_rotation = Rotation.from_quat(initial[3:7], scalar_first=True)
        target_rotation = Rotation.from_quat(target_quat, scalar_first=True)
        seed_x, target_x = (r.apply([1, 0, 0]) for r in (seed_rotation, target_rotation))
        yaw_delta = np.arctan2(target_x[1], target_x[0]) - np.arctan2(seed_x[1], seed_x[0])
        initial[3:7] = (Rotation.from_rotvec([0, 0, yaw_delta]) * seed_rotation).as_quat(scalar_first=True)
    g.configuration.update(initial)
    if legacy:
        q = solve_frames(g, frames[: first + 300], first)
        return motion_item(q, g.model, 30)
    raw = frames[first - 30 : first + 301]
    assert len(raw) == 331
    t = np.arange(549) * 0.6
    targets = [{} for _ in t]
    for bone in raw[0]:
        p = np.asarray([v[bone][0] for v in raw])
        pos = np.stack([np.interp(t, np.arange(len(raw)), col) for col in p.T], axis=1)
        rot = Slerp(
            np.arange(len(raw)), Rotation.from_quat([v[bone][1] for v in raw], scalar_first=True)
        )(t)
        for frame, xyz, quat in zip(targets, pos, rot.as_quat(scalar_first=True), strict=True):
            frame[bone] = [xyz, quat]
    return motion_item(solve_frames(g, targets, 50), g.model, 50)


@cache
def bones_converter():
    # The process pool gives each worker its own MuJoCo data and IK configuration.
    # convert() resets the warm start and all targets for every incoming clip.
    return Retargeter()


def convert(args):
    record, bones, conversion = args
    key = record["key"]
    dst = DATA / "clips" / (key + ".pkl")
    receipt = dst.with_suffix(".json")
    source = record["source"]
    path = bones / source if source.endswith(".csv") else DATA / "raw" / source
    if digest(path) != record["sha256"]:
        raise ValueError(f"Input hash mismatch for {key}")
    provenance = dict(record=record, conversion=conversion)
    if receipt.exists() and dst.exists():
        old = read(receipt)
        if old.get("provenance") == provenance and old["accepted"] and digest(dst) == old["sha256"]:
            return key, old
    if source.endswith(".csv"):
        converter = bones_converter()
        q, _ = load_csv(path, converter.gnames)
        item, report = converter.convert(q)
    else:
        item = lafan_clip(record)
        report = MotionAudit().check(item)
    if report["accepted"]:
        tmp = dst.with_suffix(".tmp")
        joblib.dump(item, tmp)
        tmp.replace(dst)
        report["sha256"] = digest(dst)
    report["provenance"] = provenance
    write(receipt, report)
    return key, report


def prepare(bones, archive, profile, workers, keys=None):
    sys.path.insert(0, str(GMR))
    with (CONFIG / "motions.tsv").open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    index = {r["key"]: r for r in records}
    if keys is not None:
        selected = set(keys)
        selected.update(index[k]["source"] for k in keys if int(index[k]["start_frame"]) == -1)
        records = [r for r in records if r["key"] in selected]
    if profile == "smoke":
        # Independent actors, the same real CSV/IK path and physics as the full job.
        groups = [
            [r for r in records if r["source"].endswith(".csv") and r["split"] == split]
            for split in ("train", "validation")
        ]
        records = [next(r for r in group if "walk" in r["key"].lower()) for group in groups]
    (DATA / "clips").mkdir(parents=True, exist_ok=True)
    (DATA / "raw").mkdir(exist_ok=True)
    xml = ET.parse(ASSETS / "pm01_edu.xml")
    ET.SubElement(
        xml.getroot().find("worldbody"),
        "geom",
        name="retarget_floor",
        type="plane",
        size="20 20 .1",
    )
    xml.write(DATA / "floor.xml")
    laf = {r["source"]: r["sha256"] for r in records if r["source"].endswith(".bvh")}
    if laf:
        seed_record = next(
            r
            for r in csv.DictReader(
                (CONFIG / "motions.tsv").read_text().splitlines(), delimiter="\t"
            )
            if r["source"] == "walk1_subject1.bvh"
        )
        laf.setdefault(seed_record["source"], seed_record["sha256"])
        from general_motion_retargeting.utils.lafan1 import load_bvh_file

        with zipfile.ZipFile(archive) as z:
            for name, sha in laf.items():
                dest = DATA / "raw" / name
                dest.write_bytes(z.read(name))
                if digest(dest) != sha:
                    raise ValueError(f"LAFAN source mismatch for {name}")
        frames, height = load_bvh_file(str(DATA / "raw/walk1_subject1.bvh"))
        seed = lafan_driver(height, False)
        for frame in frames[:31]:
            initial = seed.retarget(frame).copy()
        initial[2] += 0.05
        checked = lafan_driver(height, True)
        initial[7:] = initial[7:].clip(*checked.model.jnt_range[1:].T)
        checked.configuration.update(initial)
        initial = solve_frames(checked, frames[:31], 30)[0].copy()
        initial[2] += 0.05
        np.save(DATA / "initial.npy", initial)
    ordinary = [r for r in records if int(r["start_frame"]) >= 0]
    inputs = [
        PACKAGE / name
        for name in (
            "motions.py",
            "bones_retarget.py",
            "multimotion_audit.py",
            "retarget_limits.py",
        )
    ]
    inputs += [
        CONFIG / "lafan_edu.json",
        CONFIG / "mink-limits.patch",
        ASSETS / "sources.json",
        ASSETS / "pm01_edu.xml",
    ]
    conversion = {p.name: digest(p) for p in inputs}
    if laf:
        conversion["initial.npy"] = digest(DATA / "initial.npy")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(convert, [(r, bones, conversion) for r in ordinary]))
    manifest = []
    for split in ("train", "validation"):
        clips = {}
        for row in (r for r in records if r["split"] == split):
            key = row["key"]
            if key not in results or (keys is not None and key not in keys):
                continue
            report = results[key]
            if not report["accepted"]:
                continue
            clip = joblib.load(DATA / "clips" / (key + ".pkl"))
            if profile == "full" and split == "validation" and row["source"].endswith(".csv"):
                if len(clip["dof"]) < 500:
                    raise ValueError(f"Validation window is too short: {key}")
                clip = {
                    k: v[:500].copy() if isinstance(v, np.ndarray) else v for k, v in clip.items()
                }
            clips[key] = clip
            manifest.append(dict(row, weight=float(row["weight"])))
        if split == "train":
            for row in (r for r in records if int(r["start_frame"]) == -1):
                parent = row["source"]
                source = index[parent]
                if (
                    source["split"] not in ("train", "source")
                    or source["subject"] != row["subject"]
                ):
                    raise ValueError("Standing reference crosses the training split: " + parent)
                if not results[parent]["accepted"]:
                    results[row["key"]] = dict(
                        accepted=False, rejection_reasons=["parent motion rejected"]
                    )
                else:
                    from pm01.evaluate import standing_motion

                    item = (
                        clips[parent]
                        if parent in clips
                        else joblib.load(DATA / "clips" / (parent + ".pkl"))
                    )
                    start = standing_motion(item, parent)
                    report = MotionAudit().check(start)
                    results[row["key"]] = report
                    if report["accepted"]:
                        clips[row["key"]] = start
                        manifest.append(dict(row, weight=float(row["weight"])))
        if not clips:
            raise ValueError(f"No accepted clips in {split}; see data/clips/*.json")
        joblib.dump(clips, DATA / (split + ".pkl"))
        del clips
    train_people = {r["subject"] for r in manifest if r["split"] == "train"}
    assert train_people.isdisjoint(r["subject"] for r in manifest if r["split"] == "validation")
    write(
        DATA / "manifest.json",
        dict(
            clips=manifest,
            rejected={k: v["rejection_reasons"] for k, v in results.items() if not v["accepted"]},
        ),
    )
