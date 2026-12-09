"""Replay fitted floor rises and hand the same simulated PM01 to SONIC during or after the rise."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.evaluate import settings
from pm01.floor_prefix_search import BOUND_RAD, JOINTS, KNOTS, PrefixTeacher, prefix_actions
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def initial_features(ref, joint_ranges):
    joint = ref["dof_pos"][0] / joint_ranges
    gravity = Rotation.from_quat(ref["root_quat_w"][0], scalar_first=True).inv().apply([0, 0, -1])
    return np.r_[joint / np.sqrt(len(joint)), gravity / np.sqrt(3)]


@torch.inference_mode()
def replay(plan, teacher_path, sonic_path, fit, seeds, output, transfer_panel=None):
    protocol = read(fit / "protocol.json")
    if (protocol["plan"], protocol["teacher"]) != (digest(plan), digest(teacher_path)):
        raise ValueError("Supply the original training panel and teacher for these offsets")
    if protocol["joints"] != JOINTS or tuple(protocol["frames"]) != KNOTS or protocol["bound_rad"] != BOUND_RAD:
        raise ValueError("Incompatible joint correction")
    used = {c[0] for c in protocol["fit"] + protocol["check"]}
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds) or used.intersection(seeds):
        raise ValueError("Use distinct new starting seeds")
    fits = read(fit / "clips.json")
    rows = read(plan)["motions"]
    keys = [r["key"] for r in rows]
    if any(r["split"] != "train" for r in rows) or len(set(keys)) != len(keys) or set(keys) != fits.keys():
        raise ValueError("Expected the same set of distinct training recordings")
    sources = [r for r in rows if fits[r["key"]]["qualifies"]]
    if not read(fit / "complete.json")["qualifies"] or len(sources) < 2:
        raise ValueError("At least two training recordings must pass the prefix trial")
    targets = sources
    motions = sources
    if transfer_panel is not None:
        targets = read(transfer_panel)["motions"]
        original_hashes = {r["sha256"] for r in rows}
        if not targets or any(
            r["split"] != "train" or r["key"] in fits or r["sha256"] in original_hashes for r in targets
        ):
            raise ValueError("Use separate training recordings for cross-recording replay")
        if len({r["key"] for r in targets}) != len(targets):
            raise ValueError("Duplicate target recording key")
        motions = sources + targets
    torch.set_num_threads(1)
    cfg = settings()
    refs = load_floor_references(cfg, motions)
    sdk = StandingProbe(cfg)
    joint_ranges = np.ptp(sdk.m.jnt_range[sdk.m.dof_jntid[sdk.dq]], axis=1)
    if not np.isfinite(joint_ranges).all() or not (joint_ranges > 0).all():
        raise ValueError("Expected finite positive joint ranges")
    source_features = {r["key"]: initial_features(refs[r["key"]], joint_ranges) for r in sources}
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    teacher, sonic = load_actor(teacher_path, student=False), load_actor(sonic_path)
    result = dict(
        plan=protocol["plan"],
        teacher=protocol["teacher"],
        sonic=digest(sonic_path),
        fit=digest(fit / "clips.json"),
        split="train",
        seeds=seeds,
        cases=[],
        transfer_panel=digest(transfer_panel) if transfer_panel else None,
        matched_sources={},
    )
    if output.exists():
        raise FileExistsError(output)
    for row in targets:
        key = row["key"]
        boundary = len(refs[key]["future"])
        if boundary <= KNOTS[-1]:
            raise ValueError("The rise must extend beyond the early switch")
        ref = final_pose_hold(refs[key])
        source = key
        if transfer_panel is not None:
            feature = initial_features(refs[key], joint_ranges)
            source = min(source_features, key=lambda k: (np.linalg.norm(source_features[k] - feature), k))
        result["matched_sources"][key] = source
        actions = prefix_actions(sdk, np.array(fits[source]["offsets_rad"]))
        for seed in seeds:
            sdk.seed = seed
            for drive in ("sdk", "nominal"):
                sdk.kd = nominal.clip(*clamp) if drive == "sdk" else nominal
                for ms in (0, 20, 40):
                    controllers = {
                        "sonic": StandHandoff(sonic, None, boundary),
                        "teacher": StandHandoff(teacher, None, boundary),
                        "sonic_after_uncorrected_rise": StandHandoff(teacher, sonic, boundary),
                        "prefix_teacher": PrefixTeacher(teacher, boundary, actions),
                        "sonic_after_prefix": PrefixTeacher(
                            teacher, boundary, actions, sonic, switch_after_prefix=True
                        ),
                        "sonic_after_rise": PrefixTeacher(teacher, boundary, actions, sonic),
                    }
                    for name, ctrl in controllers.items():
                        metrics = measure_hold(sdk, cfg, ctrl, ref, ms)
                        result["cases"].append(
                            dict(clip=key, controller=name, seed=seed, damping=drive, delay_ms=ms, **metrics)
                        )
        write(output.with_suffix(".partial.json"), result)
    write(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "teacher", "sonic", "fit", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument(
        "--transfer-panel", type=Path, help="Replay distinct training recordings using the closest fitted pose"
    )
    a = p.parse_args()
    replay(a.plan, a.teacher, a.sonic, a.fit, a.seeds, a.output, a.transfer_panel)
