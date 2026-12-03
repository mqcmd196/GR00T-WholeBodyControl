"""Measure how recorded legs and root targets change closed-loop three-tracker imitation.

Recorded channels are diagnostic upper bounds. The headset-only case uses only virtual
head and hand measurements. All cases start from the same reference state.
"""

import argparse
import csv
from pathlib import Path
import tempfile

import joblib
import mujoco
from omegaconf import OmegaConf
import torch

from pm01.bones_retarget import G1_XML, load_csv
from pm01.evaluate import SDKWalk, build_references, settings, simulate
from pm01.headset_reference import ReferenceReplay, load, tracker_recording
from pm01.modalities import load_actor
from pm01.paths import CONFIG, SDK, digest, write


def token_columns(names, group):
    """Locations in the SONIC robot reference token, ordered like SDKWalk.observations."""
    legs = [i for i, name in enumerate(names) if name.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))]
    if len(names) != 24 or len(legs) != 12:
        raise ValueError("Expected the named PM01 EDU joints")
    leg_columns = [offset + 24 * t + i for offset in (1, 241) for t in range(10) for i in legs]
    groups = {
        "legs": leg_columns,
        "upper": sorted(set(range(1, 481)) - set(leg_columns)),
        "orientation": list(range(481, 541)),
        "trajectory": list(range(541, 631)),
        "root": list(range(481, 631)),
        "legs_and_root": leg_columns + list(range(481, 631)),
        "full": list(range(1, 631)),
    }
    return groups[group]


class RecordedChannels:
    def __init__(self, actor, tracker, xyz, rotations, columns, **replay_options):
        self.actor = actor
        self.replay = ReferenceReplay(self.replace, tracker, xyz, rotations, **replay_options)
        self.filled_ankle_frames = self.replay.filled_ankle_frames
        self.columns = columns

    def replace(self, predicted):
        token = predicted["tokenizer"].clone()
        token[..., self.columns] = self.reference[..., self.columns]
        return self.actor({**predicted, "tokenizer": token})

    def at(self, obs, ref, t, data, sdk):
        self.reference = obs["tokenizer"]
        return self.replay.at(obs, ref, t, data, sdk)


def run(args):
    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    clamps = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamps)
    actor = load_actor(args.policy)
    tracker = load(args.tracker)
    source = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [source.joint(i).name for i in range(1, source.njnt)]
    modes = {
        "three_points": [],
        **{f"recorded_{key}": token_columns(sdk.names, key) for key in ("legs", "root", "legs_and_root")},
    }
    with (CONFIG / "motions.tsv").open() as f:
        sources = {
            r["key"]: r["source"]
            for r in csv.DictReader(f, delimiter="\t")
            if r["split"] == "validation" and r["source"].endswith(".csv")
        }
    library = joblib.load(args.library, mmap_mode="r")
    packed = {k: library[k] for k in args.clips}
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), packed)
    rows = []
    out = dict(
        damping="sdk",
        delay_ms=20,
        start="reference",
        cases=rows,
        policy_sha256=digest(args.policy),
        tracker_sha256=digest(args.tracker),
    )
    for key in args.clips:
        poses = load_csv(args.bones / sources[key], names)[0]
        n = len(refs[key]["dof_pos"])
        if n == 500 and len(poses) >= n:
            poses = poses[:n]
        elif abs(len(poses) - n) > 2:
            raise ValueError(f"Unpaired recording: {key}")
        xyz, rotations = tracker_recording(poses, source)
        for mode in (*modes, "recorded_full"):
            ctl = (
                actor if mode == "recorded_full" else RecordedChannels(actor, tracker, xyz, rotations, modes[mode])
            )
            result = simulate(sdk, cfg, ctl, refs[key], 1)
            result.pop("velocity_xy_m_s")
            rows.append(dict(clip=key, mode=mode, **result))
        write(args.output.with_suffix(".partial.json"), out)
    write(args.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "tracker", "library", "bones", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--clips", nargs="+", required=True)
    with torch.inference_mode():
        run(p.parse_args())
