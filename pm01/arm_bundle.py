"""Package a robot-reference SONIC controller with PM01 distal arm height feedback."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch

from pm01.arm_tracking import ArmHeight, extract


def package(work, output, parent_path, verified_policy=None):
    from pm01.evaluate import SDKWalk, settings
    from pm01.modalities import load_actor
    from pm01.paths import DESCRIPTION, SDK, digest, read, write
    from pm01.validation import Export

    parent_sha = digest(parent_path)
    raw = torch.load(parent_path, weights_only=True, map_location="cpu", mmap=True)
    if "arm_tracking" in raw:
        raise ValueError("The parent already includes arm feedback")
    parent = load_actor(parent_path)
    geometry = extract(SDKWalk(settings()))
    gain = 0.65
    arm = ArmHeight(geometry, gain)
    adapters = {mode: work / "modes" / (mode + ".pt") for mode in ("smpl", "headset", "vr")}
    adapters = {mode: path for mode, path in adapters.items() if path.is_file()}
    inputs = dict(
        parent_sha256=parent_sha,
        arm_height_gain=gain,
        source_adapters={mode: digest(path) for mode, path in adapters.items()},
        sdk_model_sha256=digest(SDK / "assets/resource/robot/pm01_edu/xml/serial_pm01_edu.xml"),
        source_work=str(work.resolve()),
    )
    expected = {
        "controller/last.pt",
        "controller/robot-reference.torchscript.pt",
        *("modes/" + mode + ".pt" for mode in adapters),
    }
    extras = {
        "modes/headset-reference.pt": work / "modes/headset-reference.pt",
        "modes/five-point-reference.pt": work / "modes/five-point-reference.pt",
        "references/run-2p2.npz": work / "speed_teacher/run-2p2.npz",
    }
    extras = {name: path for name, path in extras.items() if path.is_file()}
    speed_record = work / "speed_teacher/running-source.json"
    if "references/run-2p2.npz" in extras and speed_record.exists():
        selection = read(work / "speed_teacher/teacher_selection.json")
        status = read(speed_record)
        if (not status["accepted"] or not selection["teacher_passed"]
                or selection["teacher_sha256"] != status["prior_sha256"]):
            extras.pop("references/run-2p2.npz")
        elif status["reference_sha256"] != digest(extras["references/run-2p2.npz"]):
            raise ValueError("Native running reference does not match its generation receipt")
    if extras:
        inputs["motion_inputs"] = {name: digest(path) for name, path in extras.items()}
        expected.update(extras)
    manifest = dict(**inputs, sha256={})
    if output.exists() or output.is_symlink():
        if (output / "manifest.json").is_file():
            old = read(output / "manifest.json")
            if (
                all(old.get(key) == value for key, value in inputs.items())
                and old.get("sha256", {}).keys() == expected
                and (verified_policy is None or old["sha256"]["controller/last.pt"] == digest(verified_policy))
                and all(
                    (output / name).is_file() and digest(output / name) == old["sha256"][name] for name in expected
                )
            ):
                return old
        raise FileExistsError(f"{output} exists with different inputs or incomplete contents")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for name in ("assets", "data"):
            src = work / name
            if not src.is_dir():
                raise FileNotFoundError(src)
            (bundle / name).symlink_to(src.resolve(), target_is_directory=True)
        resources = bundle / "sources"
        resources.mkdir()
        for name, src in (("sdk", SDK), ("description", DESCRIPTION), ("gmr", work / "sources/gmr")):
            if src.is_dir():
                (resources / name).symlink_to(src.resolve(), target_is_directory=True)
        (bundle / "controller").mkdir()
        model = bundle / "controller/last.pt"
        if verified_policy is None:
            torch.save(dict(policy=parent.state_dict(), arm_tracking=dict(geometry=geometry, gain=gain)), model)
        else:
            # Preserve the evaluated archive byte-for-byte after checking its full controller.
            candidate = load_actor(verified_policy)
            if not hasattr(candidate, "arm") or candidate.arm.gain != gain:
                raise ValueError("The evaluated policy has different arm feedback")
            for original, check in ((parent, candidate.actor), (arm, candidate.arm)):
                a, b = original.state_dict(), check.state_dict()
                if a.keys() != b.keys() or any(not torch.equal(a[k], b[k]) for k in a):
                    raise ValueError("The evaluated policy differs from the selected base or geometry")
            shutil.copyfile(verified_policy, model)
        sha = digest(model)
        manifest["sha256"]["controller/last.pt"] = sha
        actor = load_actor(model)
        with torch.inference_mode():
            wrapper = Export(actor).eval()
            compiled_path = bundle / "controller/robot-reference.torchscript.pt"
            compiled = torch.jit.trace(wrapper, torch.zeros(1, 1410))
            compiled.save(str(compiled_path))
            test_input = torch.randn((3, 1410), generator=torch.Generator().manual_seed(91))
            torch.testing.assert_close(torch.jit.load(str(compiled_path))(test_input), wrapper(test_input))
            manifest["sha256"]["controller/robot-reference.torchscript.pt"] = digest(compiled_path)
        (bundle / "modes").mkdir()
        for mode, src in adapters.items():
            weights = torch.load(src, weights_only=True, map_location="cpu")
            if weights["mode"] != mode or weights["controller"] != parent_sha:
                raise ValueError(f"{mode} input adapter is incompatible with the base controller")
            file = bundle / "modes" / (mode + ".pt")
            torch.save({**weights, "controller": sha}, file)
            manifest["sha256"][str(file.relative_to(bundle))] = digest(file)
        for name, path in extras.items():
            target = bundle / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            manifest["sha256"][name] = digest(target)
        write(bundle / "manifest.json", manifest)
        bundle.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Existing PM01 simulation bundle")
    parser.add_argument("--output", type=Path, required=True, help="New simulation bundle directory")
    parser.add_argument(
        "--policy",
        type=Path,
        help="Base robot-reference checkpoint; defaults to controller/last.pt in the input bundle",
    )
    parser.add_argument(
        "--verified-policy", type=Path, help="Preserve the bytes of an already evaluated equivalent controller"
    )
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    torch.set_num_threads(1)
    manifest = package(
        args.work, args.output, args.policy or args.work / "controller/last.pt", args.verified_policy
    )
    print(f"Saved {args.output} with robot-reference SHA-256 {manifest['sha256']['controller/last.pt']}")


if __name__ == "__main__":
    main()
