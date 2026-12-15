"""Assemble and check the frozen PM01 EDU simulation controllers without a training tree."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

CONFIG = Path(__file__).resolve().parent / "config"
VERSION = "pm01-edu-sim-20261215"
KNEE = "recovery/knee-rise.pt"
GETUP = "recovery/getup.pt"
PICO = "modes/pico-60ms/predictor/forecast.npz"
MODEL = "assets/model.json"
XML = "assets/pm01_edu.xml"
URDF = "assets/pm01_edu.urdf"
SDK = "sources/sdk"
MESHES = f"{SDK}/assets/resource/robot/pm01_edu/meshes"


def _read(path):
    return json.loads(path.read_text())


def _json(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def _model(src):
    model = _read(src)
    return _json({k: model[k] for k in ("joints_mujoco", "bodies_mujoco")})


def _xml(src, attribute):
    # The source MJCF names a checkout on the machine that prepared it.
    # The SDK supplies the exact same 25 meshes. Only their paths change.
    root = ET.parse(src).getroot()
    for mesh in root.findall(f".//mesh[@{attribute}]"):
        mesh.set(attribute, f"../{MESHES}/{Path(mesh.attrib[attribute]).name}")
    return ET.tostring(root) + b"\n"


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _pins():
    return _read(CONFIG / "sim-suite.json"), _read(CONFIG / "sdk-blobs.json")


def _receipt(folder):
    pins, blobs = _pins()
    expected = set(pins) | {f"{SDK}/{name}" for name in blobs}
    files = set()
    for path in folder.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Unexpected link or special file: {path}")
        if path.is_file():
            files.add(path.relative_to(folder).as_posix())
    if files - {"manifest.json"} != expected:
        raise ValueError(f"Unexpected or missing files: {sorted((files - {'manifest.json'}) ^ expected)}")
    hashes = {}
    for name in sorted(expected):
        path = folder / name
        if name in pins:
            sha = _hash(path)
            if sha != pins[name]:
                raise ValueError(f"Wrong SIM artifact: {name}")
        else:
            raw = path.read_bytes()
            blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            if blob != blobs[name.removeprefix(SDK + "/")]:
                raise ValueError(f"Wrong SDK blob: {name}")
            sha = hashlib.sha256(raw).hexdigest()
        hashes[name] = sha
    return dict(
        format=VERSION, simulation_only=True, training=False,
        ordinary="controller/last.pt", knee_rise=KNEE, stationary_getup=GETUP,
        getup_delay_ms=0, getup_requires_paused_selection=True, pico_forecast=PICO,
        sha256=hashes,
    )


def verify(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected an installed directory")
    expected = _receipt(folder)
    if (folder / "manifest.json").read_bytes() != _json(expected):
        raise ValueError("SIM manifest differs from the pinned release")
    return expected


def pack(base, knee, getup, pico, output, sdk=None):
    """Stage only the allowlisted files, then publish the verified tree in one rename."""
    if output.is_symlink() or output.exists():
        raise FileExistsError(output)
    pins, blobs = _pins()
    overrides = {KNEE: knee, GETUP: getup, PICO: pico}
    sdk = sdk or base / SDK
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "suite"
        sources = {name: overrides.get(name, base / name) for name in pins}
        sources.update({f"{SDK}/{name}": sdk / name for name in blobs})
        for name, source in sources.items():
            dest = stage / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            if name in (XML, URDF):
                dest.write_bytes(_xml(source, "file" if name == XML else "filename"))
            elif name == MODEL:
                dest.write_bytes(_model(source))
            else:
                shutil.copyfile(source, dest)
        receipt = _receipt(stage)
        (stage / "manifest.json").write_bytes(_json(receipt))
        stage.rename(output)
    return receipt


def _activate(folder, output):
    folder = folder.resolve(strict=True)
    if output.resolve().is_relative_to(folder):
        raise ValueError("Keep check output outside the suite")
    os.environ["PM01_WORK"] = str(folder)
    os.environ["PM01_SDK"] = str(folder / SDK)
    from pm01 import paths

    if paths.WORK != folder or paths.SDK != folder / SDK:
        raise RuntimeError("Start the SIM check in a fresh Python process")
    return folder


def _check_verified(folder, output):
    """Exercise the installed loaders and one fixed SDK route. Do not score unseen people."""
    folder = _activate(folder, output)
    import numpy as np
    import torch
    from pm01 import getup, headset_reference
    from pm01.check_directional_course import replay
    from pm01.modalities import ModeController, load_actor
    from pm01.pico_forecast import AdaptivePoseForecast
    from pm01.validation import Export

    torch.set_num_threads(1)
    actor = load_actor(folder / "controller/last.pt")
    load_actor(folder / KNEE)
    getup_actors = getup.load(folder / GETUP)

    compiled = torch.jit.load(str(folder / "controller/robot-reference.torchscript.pt"), map_location="cpu")
    with torch.inference_mode():
        samples = torch.randn((3, 1410), generator=torch.Generator().manual_seed(91))
        torch.testing.assert_close(compiled(samples), Export(actor)(samples))
    for mode in ("headset", "smpl", "vr"):
        weights = torch.load(folder / "modes" / f"{mode}.pt", map_location="cpu", weights_only=True)
        ModeController(actor, mode).load_adapter(weights)
    for tracker in ("headset-reference", "five-point-reference", "three-point-60ms", "five-point-60ms"):
        headset_reference.load(folder / "modes" / f"{tracker}.pt")
    predicted = AdaptivePoseForecast(folder / PICO).predict(np.zeros((20, 24, 3), dtype=np.float32))
    if predicted.shape != (6, 24, 3) or not np.isfinite(predicted).all():
        raise ValueError("Invalid local pose forecast")
    course = _read(CONFIG / "running_heading_validation.json")[0]
    output.mkdir(parents=True, exist_ok=False)
    result = replay((course, course["seeds"][0], "sdk", 0, "continuous-turn"), output=output)
    report = dict(
        manifest_sha256=_hash(folder / "manifest.json"), loader_check=True,
        getup_actors=len(getup_actors), route=result,
    )
    (output / "check.json").write_bytes(_json(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack", help="Copy reviewed artifacts to an empty, relocatable SIM tree")
    for name in ("base", "knee", "getup", "pico", "output"):
        build.add_argument("--" + name, type=Path, required=True)
    build.add_argument("--sdk", type=Path, help="SDK checkout if absent from the command bundle")
    build.add_argument("--check-output", type=Path, help="Run the SDK check after installing")
    for action in ("verify", "check", "jumps"):
        sub = commands.add_parser(action)
        sub.add_argument("--work", type=Path, required=True)
        if action != "verify":
            sub.add_argument("--output", type=Path, required=True)
        if action == "check":
            sub.add_argument("--include-jumps", action="store_true", help="Also check jump and hold trials")
    args = parser.parse_args()
    if args.command == "pack":
        receipt = pack(args.base, args.knee, args.getup, args.pico, args.output, args.sdk)
    else:
        receipt = verify(args.work)
    print(f"{receipt['format']} verified {len(receipt['sha256'])} files")
    if args.command == "check" or (args.command == "pack" and args.check_output):
        if args.command == "pack":
            report = _check_verified(args.output, args.check_output)
        else:
            report = _check_verified(args.work, args.output)
        print(json.dumps(report))
        if not report["route"]["passed"]:
            raise SystemExit(1)
    if args.command == "jumps" or (args.command == "check" and args.include_jumps):
        _activate(args.work, args.output)
        from pm01.sim_jump import check

        result = check(args.output if args.command == "jumps" else args.output / "jumps")
        print(json.dumps(result))
        if not result["matches_recorded_jumps"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
