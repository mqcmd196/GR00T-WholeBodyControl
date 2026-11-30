"""Resolve public model sources and generate local model descriptions."""

import subprocess
import sys

from pm01.paths import ASSETS, CONFIG, DESCRIPTION, GMR, SDK, digest

G1_REV = "6733128a3d8a523b1418b06bca3cdf61c8b0987f"
G1_SHA = "e6bdab3f64a39336b3d41877d4f497d05f58af275f288ec0e6746c283ded8909"
DESCRIPTION_REV = "1d2d7601f520f716863c32a83abe9c77b26ee06c"
GMR_REV = "71e02c0598f6d6c6fe1514bf1d69bc24e82f801e"
SDK_REV = "6065bb219e3c15cbf93ab240fcfd737d6f007816"


def checkout(path, url, revision, sparse=None):
    if not (path / ".git").exists():
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "remote", "add", "origin", url], check=True)
    git = ["git", "-C", str(path)]
    current = subprocess.run(
        [*git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True
    )
    if current.returncode == 0 and current.stdout.strip() == revision:
        return
    if current.returncode == 0:
        raise ValueError(f"{path} must be at {revision}")
    if sparse:
        subprocess.run([*git, "sparse-checkout", "set", *sparse], check=True)
    subprocess.run([*git, "fetch", "--depth=1", "origin", revision], check=True)
    subprocess.run([*git, "checkout", "-q", "--detach", revision], check=True)


def prepare(checkpoint, gmr_origin, sdk_cache=False):
    import torch
    from huggingface_hub import hf_hub_download
    from types import SimpleNamespace
    from pm01.release_weights import WeightUnpickler
    from pm01.paths import write

    if not checkpoint:
        checkpoint = hf_hub_download("nvidia/GEAR-SONIC", "sonic_release/last.pt", revision=G1_REV)
    if digest(checkpoint) != G1_SHA:
        raise ValueError("The requested G1 checkpoint does not match the pinned release")
    checkout(
        DESCRIPTION,
        "https://github.com/engineai-robotics/engineai_robotics_description.git",
        DESCRIPTION_REV,
        ["pm01_edu"],
    )
    checkout(GMR, gmr_origin or "https://github.com/engineai-robotics/GMR.git", GMR_REV)
    git = ["git", "-C", str(GMR), "apply"]
    patch = str(CONFIG / "mink-limits.patch")
    if subprocess.run([*git, "--reverse", "--check", patch], capture_output=True).returncode:
        subprocess.run([*git, patch], check=True)
    if sdk_cache:
        from pm01.paths import read
        import hashlib

        for name, expected in read(CONFIG / "sdk-blobs.json").items():
            b = (SDK / name).read_bytes()
            if hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest() != expected:
                raise ValueError(f"SDK blob differs: {name}")
    else:
        checkout(
            SDK,
            "https://github.com/engineai-robotics/engineai_robotics_native_sdk.git",
            SDK_REV,
            ["assets/config/pm01_edu", "assets/resource"],
        )
    subprocess.run([sys.executable, "-m", "pm01.prepare_assets"], check=True)
    loader = SimpleNamespace(__name__="pinned_sonic_release", Unpickler=WeightUnpickler)
    release = torch.load(
        checkpoint, map_location="cpu", mmap=True, weights_only=False, pickle_module=loader
    )
    path = ASSETS / "g1_policy.pt"
    temp = path.with_suffix(".tmp")
    torch.save(release["policy_state_dict"], temp)
    temp.replace(path)
    write(
        ASSETS / "sources.json",
        dict(
            g1=G1_REV,
            checkpoint_sha256=G1_SHA,
            description=DESCRIPTION_REV,
            sdk=SDK_REV,
            gmr=GMR_REV,
            gmr_patch=digest(CONFIG / "mink-limits.patch"),
        ),
    )


def sdk_drive():
    """Record SDK joint viscosity by name outside the Isaac Kit Python process."""
    import mujoco
    from omegaconf import OmegaConf
    from pm01.paths import write

    model_file = SDK / "assets/resource/pm01_edu.xml"
    config_file = SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    model = mujoco.MjModel.from_xml_path(str(model_file))
    passive = {
        model.joint(i).name: float(model.dof_damping[model.jnt_dofadr[i]])
        for i in range(1, model.njnt)
    }
    if len(passive) != 24:
        raise ValueError("Expected 24 named serial-SDK joints")
    clamp = OmegaConf.load(config_file).joint_override_converter_param.damping_clamp
    write(
        ASSETS / "sdk_drive.json",
        dict(
            model_sha256=digest(model_file),
            config_sha256=digest(config_file),
            passive=passive,
            damping_clamp=list(clamp),
        ),
    )
