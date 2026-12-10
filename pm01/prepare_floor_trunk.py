"""Prepare a matched floor teacher with the collision dimensions of the official SDK trunk."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from omegaconf import OmegaConf

from pm01.floor_trunk_geometry import TRUNK, collisions
from pm01.paths import SDK, digest, read, write
from pm01.prepare_floor_support_points import prepare as support_points


def geometry(model):
    result = {}
    for link in TRUNK:
        shapes = []
        for g in collisions(model, link):
            kind = int(model.geom_type[g])
            if kind not in (2, 6) or not np.array_equal(model.geom_quat[g], [1., 0., 0., 0.]):
                raise ValueError(f"Expected an aligned box or sphere on {link}")
            shapes.append(dict(kind="sphere" if kind == 2 else "box", pos=model.geom_pos[g].tolist(),
                               size=model.geom_size[g, :1 if kind == 2 else 3].tolist()))
        if not shapes:
            raise ValueError(f"No collision primitives on {link}")
        result[link] = shapes
    return result


def vector(values):
    return " ".join(map(str, values))


def replace_primitives(source, target, before, after):
    tree = ET.parse(source)
    urdf = source.suffix == ".urdf"
    for link in TRUNK:
        if urdf:
            elements = tree.findall(f"./link[@name='{link}']/collision")
        else:
            elements = [e for e in tree.findall(f".//body[@name='{link}']/geom")
                        if int(e.get("contype", "1")) or int(e.get("conaffinity", "1"))]
        for element, old, new in zip(elements, before[link], after[link], strict=True):
            if old["kind"] != new["kind"]:
                raise ValueError(f"Collision type changed on {link}")
            kind = old["kind"]
            if urdf:
                primitive = element.find(f"geometry/{kind}")
                pose = element.find("origin")
                if primitive is None or not np.allclose(np.fromstring(pose.get("rpy", "0 0 0"), sep=" "), 0):
                    raise ValueError(f"Unsupported source collision on {link}")
                attr, factor = ("radius", 1) if kind == "sphere" else ("size", 2)
                pos_key = "xyz"
            else:
                primitive = pose = element
                if element.get("type", "sphere") != kind:
                    raise ValueError(f"Unexpected MJCF primitive on {link}")
                attr, factor, pos_key = "size", 1, "pos"
            np.testing.assert_allclose(np.fromstring(primitive.get(attr), sep=" "), np.array(old["size"]) * factor)
            np.testing.assert_allclose(np.fromstring(pose.get(pos_key), sep=" "), old["pos"])
            primitive.set(attr, vector(np.array(new["size"]) * factor))
            pose.set(pos_key, vector(new["pos"]))
    for mesh in tree.iter("mesh"):
        key = "filename" if urdf else "file"
        mesh.set(key, str((source.parent / mesh.attrib[key]).resolve(strict=True)))
    tree.write(target, encoding="utf-8", xml_declaration=True)


def prepare(parent, output, sdk_xml):
    parent, output = parent.resolve(strict=True), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    old = read(parent / "decision.json")
    initial = parent / "teacher/initial.pt"
    if (cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.FloorContactStateCallback"
            or old["source_actor_critic_adam_scheduler"] != digest(initial)):
        raise ValueError("Expected the recorded regional contact teacher initialization")
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.FloorTrunkGeometryCallback"
    orig = parent / "assets"
    before = geometry(mujoco.MjModel.from_xml_path(str(orig / "pm01_edu.xml")))
    goal = geometry(mujoco.MjModel.from_xml_path(str(sdk_xml)))
    if before == goal:
        raise ValueError("The models already have the same trunk primitives")
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "trial"
        assets = stage / "assets"
        assets.mkdir(parents=True)
        (stage / "teacher").mkdir()
        for file in ("pm01_edu.xml", "pm01_edu.urdf", "pm01_floating.urdf"):
            replace_primitives(orig / file, assets / file, before, goal)
        if geometry(mujoco.MjModel.from_xml_path(str(assets / "pm01_edu.xml"))) != goal:
            raise ValueError("Compiled training model differs from the SDK trunk geometry")
        meta = read(orig / "model.json")
        meta.update(urdf=str(output / "assets/pm01_edu.urdf"), mjcf=str(output / "assets/pm01_edu.xml"))
        write(assets / "model.json", meta)
        for file in ("sdk_drive.json", "g1_policy.pt", "sources.json"):
            (assets / file).symlink_to((orig / file).resolve(strict=True))
        (stage / "sources").symlink_to((parent / "sources").resolve(strict=True), target_is_directory=True)
        (stage / "data").symlink_to((parent / "data").resolve(strict=True), target_is_directory=True)
        for file in ("contact.json", "daily.json", "floor_resets.json", "stationary-clearances.json",
                     "lying-training-panel.json", "exercise-panel.json", "floor-com.npz"):
            shutil.copyfile(parent / file, stage / file)
        support_points(stage / "lying-training-panel.json", stage / "floor-support.npz", assets=assets)
        with np.load(parent / "floor-support.npz") as base, np.load(stage / "floor-support.npz") as changed:
            for k in ("keys", "bodies"):
                np.testing.assert_array_equal(base[k], changed[k])
            same = ~np.isin(base["bodies"], TRUNK)
            for k in ("points", "active"):
                np.testing.assert_array_equal(base[k][:, :, same], changed[k][:, :, same])
        for file in ("initial.pt", "last.pt"):
            shutil.copyfile(initial, stage / "teacher" / file)
        OmegaConf.save(cfg, stage / "teacher/train.yaml", resolve=False)
        write(stage / "trunk-geometry.json", dict(previous=before, expected=goal, sdk_sha256=digest(sdk_xml)))
        write(stage / "decision.json", {k: old[k] for k in ("source_actor_critic_adam_scheduler", "parent_teacher", "updates")})
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sdk-xml", type=Path, default=SDK / "assets/resource/pm01_edu.xml")
    prepare(**vars(p.parse_args()))
