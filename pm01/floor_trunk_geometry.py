"""Measure how SDK and retargeting trunk collision geometry affect unassisted training starts."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_contact_state import SDKContactState
from pm01.floor_stand_handoff import StandingProbe, StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

TRUNK = ("LINK_BASE", "LINK_TORSO_YAW", "LINK_HEAD_YAW")


def collisions(model, link):
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(link).id
            and (model.geom_contype[g] or model.geom_conaffinity[g])]


def training_trunk(original, source, sdk_xml):
    """Recompile the SDK plant with only the local dimensions and offsets of four primitives copied."""
    spec = mujoco.MjSpec.from_file(str(sdk_xml))
    edited = []
    for link in TRUNK:
        source_ids = collisions(source, link)
        target_ids = collisions(original, link)
        geoms = [g for g in spec.body(link).geoms if g.contype or g.conaffinity]
        if len(source_ids) != len(geoms) or len(geoms) != len(target_ids):
            raise ValueError(f"Collision shape count differs on {link}")
        for src, target, geom in zip(source_ids, target_ids, geoms):
            if (source.geom_type[src] != int(geom.type) or int(geom.type) != original.geom_type[target]
                    or geom.type not in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_BOX)
                    or not np.allclose(source.geom_quat[src], original.geom_quat[target])):
                raise ValueError(f"Unexpected primitive or orientation on {link}")
            geom.size = source.geom_size[src]
            geom.pos = source.geom_pos[src]
            edited.append((src, target))
    variant = spec.compile()
    for name in ("names", "geom_bodyid", "geom_type", "geom_quat", "geom_contype", "geom_conaffinity",
                 "geom_friction", "body_mass", "body_inertia", "body_pos", "body_ipos", "body_iquat",
                 "jnt_pos", "jnt_axis", "jnt_range", "dof_damping", "dof_armature", "actuator_gear",
                 "actuator_trnid", "actuator_ctrlrange"):
        np.testing.assert_array_equal(getattr(original, name), getattr(variant, name))
    for name in ("geom_pos", "geom_size"):
        expected = getattr(original, name).copy()
        for src, target in edited:
            expected[target] = getattr(source, name)[src]
        np.testing.assert_array_equal(getattr(variant, name), expected)
    if not any(np.any(original.geom_size[g] != variant.geom_size[g]) for _, g in edited):
        raise ValueError("The models have identical trunk dimensions")
    return variant


class TrunkProbe(StandingProbe):
    def init(self, ref):
        self.trunk_load = []
        return super().init(ref)

    def errors(self, data, ref, t):
        errors = super().errors(data, ref, t)
        self.trunk_load.append(float(self.contact_state.fractions(self.m, data)[-1]))
        return errors


@torch.inference_mode()
def evaluate(panel, report, teacher, source_xml, output, seeds):
    if output.exists() or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Use a fresh output path and distinct reset seeds")
    baseline = read(report)
    if (baseline["split"] != "train" or baseline["teacher"] != digest(teacher) or baseline["plan"] != digest(panel)
            or baseline["start_frames"] != [0] or baseline["hold_ticks"] != 100):
        raise ValueError("Expected the matching training-only SDK report")
    previously = {(r["clip"], r["seed"], r["delay_ms"]): r for r in baseline["cases"]
                  if r["damping"] == "sdk" and r["controller"] == "teacher" and r["seed"] in seeds
                  and r["delay_ms"] in (0, 40)}
    rows = [r for r in read(panel)["motions"] if r["split"] == "train" and (r["key"], seeds[0], 0) in previously]
    if not rows or len(previously) != len(rows) * len(seeds) * 2:
        raise ValueError("Training clips, delays and reset seeds must be paired")
    torch.set_num_threads(1)
    cfg = settings()
    refs = load_floor_references(cfg, rows)
    actor = load_actor(teacher, student=False)
    official, alternate = TrunkProbe(cfg), TrunkProbe(cfg)
    sdk_xml = SDK / "assets/resource/pm01_edu.xml"
    source = mujoco.MjModel.from_xml_path(str(source_xml))
    alternate.m = training_trunk(official.m, source, sdk_xml)
    alternate.contact_state = SDKContactState(alternate.m)
    clamp = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
                           ).joint_override_converter_param.damping_clamp
    for probe in (official, alternate):
        probe.kd = probe.kd.clip(*clamp)
    saved = dict(panel=digest(panel), source_report=digest(report), teacher=digest(teacher),
                 sdk_xml=digest(sdk_xml), training_xml=digest(source_xml), split="train", cases=[])
    for row in rows:
        clip = row["key"]
        ref = refs[clip]
        hold = final_pose_hold(ref)
        boundary = len(ref["future"])
        for seed in seeds:
            for ms in (0, 40):
                pair = dict(clip=clip, seed=seed, delay_ms=ms, source=row.get("source"))
                for key, probe in (("official", official), ("training_trunk", alternate)):
                    probe.seed = seed
                    outcome = measure_hold(probe, cfg, StandHandoff(actor, None, boundary), hold, ms)
                    forces = np.abs(probe.trunk_load)
                    if not len(forces) or not np.isfinite(forces).all():
                        raise ValueError("Missing trunk contact measurements")
                    if key == "official" and any(outcome[k] != previously[clip, seed, ms][k]
                                                 for k in ("survival_s", "source_recovered", "strict_hold", "first_failure")):
                        raise ValueError(f"Official SDK failed to reproduce {clip}/{seed}/{ms}")
                    outcome.update(frames=len(forces), loaded_ticks=int((forces >= .1).sum()),
                                   early_load_peak=float(max(forces[:10])))
                    pair[key] = outcome
                saved["cases"].append(pair)
        write(output.with_suffix(".partial.json"), saved)
    write(output, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "report", "teacher", "source-xml", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    evaluate(**vars(parser.parse_args()))
