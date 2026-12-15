"""Recover the five measured SDK contact inputs paired with verified get-up demonstrations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from pm01.evaluate import settings
from pm01.floor_contact_state import GROUPS
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot


def load(path, dataset_hash, samples):
    spec = read(path / "contacts.json")
    file = path / "contacts.npy"
    if spec["dataset"] != dataset_hash or spec["names"] != list(GROUPS) or spec["sha256"] != digest(file):
        raise ValueError("Unpaired SDK contact demonstrations")
    loads = np.load(file, allow_pickle=False)
    if loads.shape != (samples, len(GROUPS)) or not np.isfinite(loads).all() or abs(loads).max() > 2:
        raise ValueError("Invalid measured regional loads")
    return loads


@torch.inference_mode()
def prepare(dataset, knee_panel, knee_checkpoint, output):
    torch.set_num_threads(1)
    spec = read(dataset / "dataset.json")
    if (
        spec["dataset"] != digest(dataset / "dataset.npz")
        or spec["knee_panel"] != digest(knee_panel)
        or spec["knee_policy"] != digest(knee_checkpoint)
        or spec["independent_test_used"]
    ):
        raise ValueError("Changed training inputs")
    cfg = settings()
    sdk = robot(cfg)
    actor = load_actor(knee_checkpoint)
    knees = [r for r in read(knee_panel)["motions"] if r["key"] in spec["knee_keys"]]
    if len(knees) != len(spec["knee_keys"]) or any(r["split"] != "train" for r in knees):
        raise ValueError("Unexpected knee panel")
    refs = load_floor_references(cfg, knees)
    files = {Path(k).stem: Path(k) for k in spec["files"]}
    groups = []
    counts = []
    with np.load(dataset / "dataset.npz", allow_pickle=False) as f:
        qpos, qvel, labels = (f[k] for k in ("qpos", "qvel", "labels"))
    start = 0
    for source in spec["sources"]:
        key = source["key"]
        end = start + source["frames"]
        if source["kind"] == "floor":
            file = files[key]
            if spec["files"][str(file)] != digest(file):
                raise ValueError("Changed contact recording")
            with np.load(file, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["qpos"], qpos[start:end])
                np.testing.assert_array_equal(f["qvel"], qvel[start:end])
                paired = f["measured_contact_loads"].reshape(end - start, len(GROUPS))
                actions = f["action"]
        elif source["kind"] == "knee":
            ref = refs[key]
            sdk.seed = 0
            sdk.reset_ref = ref
            sdk.command = final_pose_hold(ref)
            sdk.clock = np.arange(len(sdk.command["future"]))
            measured = []
            commands = []

            class Record(StandHandoff):
                def at(self, obs, rr, t, data, sim):
                    np.testing.assert_allclose(data.qpos, qpos[start + t], rtol=0, atol=1e-7)
                    np.testing.assert_allclose(data.qvel, qvel[start + t], rtol=0, atol=2e-6)
                    measured.append(sim.contact_state.fractions(sim.m, data).clip(-2, 2))
                    a = super().at(obs, rr, t, data, sim)
                    commands.append(a.flatten().numpy().clip(-20, 20))
                    return a

            result = measure_hold(sdk, cfg, Record(actor, None, len(ref["future"])), sdk.command, 0)
            if not result["strict_hold"]:
                raise ValueError("Original knee trajectory did not reproduce")
            paired, actions = np.stack(measured), np.stack(commands)
        else:
            raise ValueError("Unrecognized demonstration")
        physical_actions = np.clip(sdk.offset + actions.reshape(-1, 24) * sdk.scale, *sdk.limits) - sdk.offset
        np.testing.assert_allclose(physical_actions, labels[start:end], rtol=0, atol=2e-6)
        if paired.shape != (end - start, len(GROUPS)):
            raise ValueError("Missing contact frames")
        counts.append(
            dict(
                key=key,
                kind=source["kind"],
                frames=end - start,
                loaded_frames=(np.abs(paired) >= 0.10).sum(axis=0).tolist(),
            )
        )
        groups.append(paired)
        start = end
    if start != spec["frames"] or len(qpos) != start:
        raise ValueError("Incomplete demonstration coverage")
    output.mkdir(parents=True, exist_ok=True)
    file = output / "contacts.npy"
    np.save(file, np.concatenate(groups).astype(np.float32), allow_pickle=False)
    write(
        output / "contacts.json",
        dict(dataset=spec["dataset"], sha256=digest(file), names=list(GROUPS), sources=counts),
    )
    load(output, spec["dataset"], start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "knee-panel", "knee-checkpoint", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    prepare(**vars(parser.parse_args()))
