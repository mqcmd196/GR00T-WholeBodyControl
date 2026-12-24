"""Measure a teacher and its student on train-only LAFAN walks from the official SDK stance.

The entry gate ends after the 100-tick hold and 50-tick transition. A complete
trial must also survive the original motion. No policy fitting or W&B requests.
"""

import argparse
from collections import Counter
import fcntl
from itertools import product
import math
import os
from pathlib import Path
from statistics import mean
import tempfile

from pm01.compare_stand_entry import passed_entry
from pm01.verify_recipe import panel, require
from pm01.walk_sampling import training_walks

POLICIES = ("teacher", "student")
DRIVES = ("nominal", "sdk")
DELAYS = (0, 20, 40)


def training_sources(manifest, expected):
    """Select original walks only. Synthetic prefixes are not independent training records."""
    rows = manifest["clips"]
    require(len(rows) == len({r["key"] for r in rows}), "Duplicate motion keys")
    require({r["split"] for r in rows} == {"train", "validation"}, "Unexpected split")
    train = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] != "train"]
    for field in ("subject", "source"):
        require({r[field] for r in train}.isdisjoint(r[field] for r in held), f"Overlapping {field}")
    weights = training_walks(manifest)
    require(len(weights) == expected > 0, "Unexpected training walk count")
    require(all(math.isfinite(w) and w > 0 for w in weights.values()), "Invalid training weights")
    return {r["key"]: r for r in train if r["key"] in weights}


def phase(row):
    if row["completed"]:
        return "complete"
    if row["survival_s"] <= 2.0:
        return "hold"
    return "transition" if not passed_entry(row) else "walk"


def report(rows, geometry):
    """Pair identical controls and distinguish source success from student-only failures."""
    starts = panel(rows, ("clip", "policy", "start"))
    require(starts == set(product(geometry, POLICIES, ("official_stand",))), "Unexpected clips or policies")
    paired = {}
    for row in rows:
        c, t = row["completed"], row["survival_s"]
        n = geometry[row["clip"]]["ticks"]
        require(type(c) is bool and c == (row["first_failure"] is None), "Invalid termination")
        tick = round(t * 50)
        require(math.isclose(tick / 50, t) and 0 < tick <= n and (not c or tick == n), "Invalid survival time")
        require(row["phase"] == phase(row) and row["entry"] == passed_entry(row), "Invalid entry")
        paired.setdefault((row["clip"], row["damping"], row["delay_ms"]), {})[row["policy"]] = row

    def compare(cases):
        def results(metric):
            return dict(
                teacher=sum(x["teacher"][metric] for x in cases),
                student=sum(x["student"][metric] for x in cases),
                teacher_only=sum(x["teacher"][metric] and not x["student"][metric] for x in cases),
                student_only=sum(x["student"][metric] and not x["teacher"][metric] for x in cases),
            )

        return dict(
            pairs=len(cases),
            entry=results("entry"),
            full=results("completed"),
            mean_s={a: mean(x[a]["survival_s"] for x in cases) for a in POLICIES},
            phases={a: dict(Counter(x[a]["phase"] for x in cases)) for a in POLICIES},
        )

    summary = compare(list(paired.values()))
    summary["by_delay_ms"] = {str(ms): compare([v for k, v in paired.items() if k[2] == ms]) for ms in DELAYS}
    by_clip = {c: compare([v for k, v in paired.items() if k[0] == c]) for c in sorted(geometry)}
    candidates = {}
    for metric in ("entry", "full"):
        # Six of six, before geometry screening. No validation scores enter this list.
        all_six = [k for k, v in by_clip.items() if v[metric]["teacher"] == 6]
        gap = [k for k in all_six if by_clip[k][metric]["teacher_only"] > 0]
        candidates[metric] = dict(
            teacher_all_six=all_six,
            student_gap=gap,
            gap_geometry_pass=[k for k in gap if geometry[k]["audit"]["accepted"]],
        )
    return dict(summary=summary, by_clip=by_clip, candidates=candidates)


def endpoints(sim, data, ref, tick, failure):
    """Read side and ground reaction at the original terminal tick without advancing physics."""
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation

    from pm01.evaluate import EE, rot

    delta = (rot(data.xquat[sim.base]) * rot(ref["root_quat_w"][tick]).inv()).as_quat()
    heading = Rotation.from_quat([0.0, 0.0, *delta[2:]])
    anchor = data.xpos[sim.base].copy()
    anchor[2] = ref["root_pos_w"][tick, 2]
    goal = heading.apply(ref["body_pos_w"][tick, sim.ee_ref] - ref["root_pos_w"][tick]) + anchor
    actual = data.xpos[sim.ee]
    error = goal - actual
    distance = np.linalg.norm(error[:2], axis=1)
    height = np.abs(error[:, 2])
    sides = {}
    if failure:
        for reason, values in (("foot_pos_xyz", distance), ("ee_body_pos", height)):
            require(math.isclose(max(values), failure["errors"][reason]), "SDK termination mismatch")
            if reason in failure["reasons"]:
                sides[reason] = EE[int(values.argmax())]
    floor = sim.m.geom("floor").id
    feet = [sim.m.body("LINK_FOOT_" + side).id for side in ("L", "R")]
    loads = np.zeros(2)
    force = np.zeros(6)
    for i, contact in enumerate(data.contact):
        if contact.efc_address < 0 or floor not in contact.geom:
            continue
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        body = sim.m.geom_bodyid[other]
        if body in feet:
            mujoco.mj_contactForce(sim.m, data, i, force)
            vertical = (force[:3] @ contact.frame.reshape(3, 3))[2]
            loads[feet.index(body)] += vertical if contact.geom1 == floor else -vertical
    return dict(
        tick=tick + 1,
        failed_links=sides,
        foot_load_bw_lr=(loads / sim.contact_state.weight).tolist(),
        desired_ankle_span_m=float(np.linalg.norm(goal[0, :2] - goal[1, :2])),
        ankle_span_m=float(np.linalg.norm(actual[0, :2] - actual[1, :2])),
        error_m=dict(zip(EE, error.tolist(), strict=True)),
    )


def measure_clip(cfg, sim, actors, key, ref, clamp, audit):
    import numpy as np

    from pm01.evaluate import with_standing_start

    joined = with_standing_start(sim, ref, cfg.manager_env.commands.motion.body_names)
    q = joined["dof_pos"][:, np.argsort(sim.q)]
    first = joined["body_pos_w"][150, sim.ee_ref]
    geometry = dict(
        ticks=len(q),
        root_height_m=float(joined["root_pos_w"][150, 2]),
        ankle_span_m=float(np.linalg.norm(first[0, :2] - first[1, :2])),
        ankle_height_m_lr=first[:2, 2].tolist(),
        elbow_height_m_lr=first[2:, 2].tolist(),
        audit=audit.check(
            dict(fps=50, dof=q, root_trans_offset=joined["root_pos_w"], root_rot=joined["root_quat_w"])
        ),
    )
    nominal = sim.kd.copy()
    cases = []
    for drive, ms, (name, actor) in product(DRIVES, DELAYS, actors.items()):
        sim.kd = nominal if drive == "nominal" else nominal.clip(*clamp)
        result = simulate_case(sim, cfg, actor, joined, ms)
        cases.append(dict(clip=key, policy=name, start="official_stand", damping=drive, delay_ms=ms, **result))
    sim.kd = nominal
    return dict(geometry=geometry, cases=cases)


def simulate_case(sim, cfg, actor, joined, ms):
    from pm01.evaluate import simulate

    result = simulate(sim, cfg, actor, joined, ms // 20)
    tick = len(result.pop("velocity_xy_m_s")) - 1
    end = endpoints(sim, sim.last_data, joined, tick, result["first_failure"])
    return dict(**result, phase=phase(result), entry=passed_entry(result), terminal=end)


def inputs(work, expected):
    import torch

    from pm01.paths import CONFIG, SDK, digest, read
    from pm01.select_teacher import check_selection

    prepared = read(work / "prepared.json")
    for file in ("data/manifest.json", "data/train.pkl"):
        require(prepared[file] == digest(work / file), f"Changed prepared training input {file}")
    sources = training_sources(read(work / "data/manifest.json"), expected)
    recipe = read(work / "recipe.json")
    settings = recipe["settings"]
    if "teacher_selection_sha256" in recipe:
        check_selection(work, recipe)
    for key, file in (("student_config", "student.yaml"), ("training_config", "training.yaml")):
        require(settings[key] == digest(CONFIG / file), "Changed training configuration")
    policies = {}
    for name, stage in zip(POLICIES, ("teacher", "distill"), strict=True):
        path = work / stage / "last.pt"
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        step = settings["updates"][stage]
        require(step == state["updates"] and state["policy"], "Unexpected policy or update count")
        policies[name] = dict(sha256=digest(path), updates=step)
    require(
        read(work / "distill/complete.json")["updates"] == policies["student"]["updates"], "Incomplete student"
    )
    pkg = Path(__file__).parent
    return dict(
        sources=sources,
        policies=policies,
        independent_test_used=False,
        validation_scored=False,
        train_sha256=prepared["data/train.pkl"],
        manifest_sha256=prepared["data/manifest.json"],
        recipe_sha256=digest(work / "recipe.json"),
        workers=1,
        gpu_seconds=0,
        source={
            "/".join(p.parts[-2:]): digest(p)
            for p in (
                Path(__file__),
                pkg / "evaluate.py",
                pkg / "plant.py",
                pkg / "multimotion_audit.py",
                pkg / "modalities.py",
                pkg / "models.py",
                pkg / "walk_sampling.py",
                pkg / "compare_stand_entry.py",
                CONFIG / "ordering.json",
                work / "assets/pm01_edu.xml",
                work / "assets/pm01_edu.urdf",
                SDK / "assets/resource/pm01_edu.xml",
                SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml",
                SDK / "assets/config/pm01_edu/pd_stand/robot.yaml",
                SDK / "assets/config/pm01_edu/model/default.yaml",
            )
        },
    )


def score(work, out, spec):
    import joblib
    from omegaconf import OmegaConf
    import torch

    from pm01.evaluate import OfficialStand, SDKWalk, build_references, settings, stand_pose
    from pm01.modalities import load_actor
    from pm01.multimotion_audit import MotionAudit
    from pm01.paths import SDK, digest, read, write

    class ObservedStand(OfficialStand):
        def init(self, ref):
            self.last_data = super().init(ref)
            return self.last_data

    cfg = settings()
    sim = ObservedStand(cfg, stand_pose(SDKWalk(cfg).names))
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    train = joblib.load(work / "data/train.pkl", mmap_mode="r")
    manifest = read(work / "data/manifest.json")
    require(
        set(train) == {r["key"] for r in manifest["clips"] if r["split"] == "train"}, "Unexpected training library"
    )
    keys = sorted(spec["sources"])
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), {k: train[k] for k in keys})
    actors = dict(
        teacher=load_actor(work / "teacher/last.pt", student=False), student=load_actor(work / "distill/last.pt")
    )
    audit = MotionAudit()
    rows = []
    geometry = {}
    marker = out / "progress.json"
    hashes = read(marker)["clips"] if marker.exists() else {}
    require(list(hashes) == keys[: len(hashes)], "Unexpected resume position")
    for i, key in enumerate(keys):
        path = out / "clips" / f"{i:03}.json"
        if key not in hashes:
            with torch.inference_mode():
                trial = measure_clip(cfg, sim, actors, key, refs[key], clamp, audit)
            report(trial["cases"], {key: trial["geometry"]})
            write(path, trial)
            hashes[key] = digest(path)
            write(marker, dict(clips=hashes, completed_clips=len(hashes), total_clips=len(keys)))
            print(f"{i + 1}/{len(keys)} {key}", flush=True)
        require(hashes[key] == digest(path), "Changed clip measurement")
        trial = read(path)
        report(trial["cases"], {key: trial["geometry"]})
        geometry[key] = trial["geometry"]
        rows.extend(trial["cases"])
    require(inputs(work, len(keys)) == spec, "Inputs changed during evaluation")
    data = report(rows, geometry)
    write(out / "report.json", dict(inputs=spec, cases=rows, geometry=geometry, **data))
    write(
        out / "complete.json",
        dict(
            inputs_sha256=digest(out / "inputs.json"),
            report_sha256=digest(out / "report.json"),
            cases=len(rows),
            clips=len(geometry),
            independent_test_used=False,
        ),
    )
    print(data["summary"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expected-clips", type=int, default=41)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    work, out = args.work.resolve(), args.out.resolve()
    if out.is_relative_to(work) or work.is_relative_to(out):
        p.error("Use a separate output folder")
    os.environ["PM01_WORK"] = str(work)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    import torch

    from pm01.paths import digest, read, write

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = inputs(work, args.expected_clips)
        path = out / "inputs.json"
        if path.exists():
            require(read(path) == spec, "Different training comparison")
        else:
            require(all(p.name == ".lock" for p in out.iterdir()), "Use an empty output directory")
            write(path, spec)
        complete = out / "complete.json"
        if complete.exists():
            saved = read(complete)
            require(
                saved["report_sha256"] == digest(out / "report.json") and saved["inputs_sha256"] == digest(path),
                "Changed report",
            )
            return
        if not args.prepare_only:
            score(work, out, spec)


if __name__ == "__main__":
    main()
