"""Prepare equal-recording supervised batches from verified floor-rise actuator demonstrations."""

import argparse
from pathlib import Path

import numpy as np
import torch

from pm01.paths import digest, read, write


@torch.inference_mode()
def prepare(audit_path, capture_path, teacher_path, output):
    from pm01.floor_approach_command import loaded_hold
    from pm01.floor_physical_references import REPLAY_SEEDS
    from pm01.floor_pose_transfer import DELAYS
    from pm01.modalities import load_actor

    audit, capture = read(audit_path), read(capture_path)
    if (
        not audit["eligible"]
        or audit["capture"] != digest(capture_path)
        or audit["split"] != "train"
        or audit["independent_test_used"]
        or audit["teacher"] != digest(teacher_path)
    ):
        raise ValueError("Expected physically replicated, train-only actuator demonstrations")
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    actor = load_actor(teacher_path, student=False)
    network = actor.actor_module
    entries, features, targets, lengths = [], [], [], []
    conditions = {(seed, delay) for seed in REPLAY_SEEDS for delay in DELAYS}
    for key in sorted(audit["accepted"]):
        row, original = audit["reports"][key], capture["records"][key]
        path = Path(row["path"])
        cases = row["cases"]
        if (
            not row["qualifies"]
            or not original["geometry"]["accepted"]
            or original["split"] != "train"
            or original["initial_height_change_m"] > 0.005
            or original["initial_joint_change_rad"] > 0.05
            or len(cases) != len(conditions)
            or {(c["seed"], c["delay_ms"]) for c in cases} != conditions
            or not all(map(loaded_hold, cases))
            or digest(path) != row["sha256"]
        ):
            raise ValueError(f"Incomplete physical evidence for {key}")
        with np.load(path, allow_pickle=False) as data:
            if data["joint_names"].tolist() != network.pm_joint_names:
                raise ValueError("Actuator names differ from the teacher")
            obs = {
                k: torch.from_numpy(data[k])
                for k in ("actor_obs", "tokenizer", "measured_contact_loads", "measured_pelvis_vertical")
            }
            x, q0 = network.features(obs)
            offset = (q0 - network.action_offset) / network.action_scale
            label = torch.from_numpy(data["action"])
            residual = label - offset
            reconstructed = network.network(x) + offset
            torch.testing.assert_close(reconstructed, torch.from_numpy(data["feedback"]), atol=2e-5, rtol=1e-5)
            if not torch.isfinite(x).all() or not torch.isfinite(residual).all() or label.abs().max() > 20:
                raise ValueError("Nonfinite inputs or invalid actuator labels")
        if len(x) != row["frames"] or len(x) != len(residual):
            raise ValueError("Unpaired physical samples")
        entries.append(
            dict(
                key=key,
                source=original["source"],
                donor_source=original["donor_source"],
                person=row["subject"],
                frames=len(x),
                demonstration_sha256=row["sha256"],
            )
        )
        lengths.append(len(x))
        features.append(x)
        targets.append(residual)
    if len({r["person"] for r in entries}) < 2 or len({r["source"] for r in entries}) != len(entries):
        raise ValueError("Distinct original recordings from at least two people are required")
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "samples.pt"
    torch.save(
        dict(features=torch.cat(features), target=torch.cat(targets), lengths=torch.tensor(lengths)), dataset
    )
    write(
        output / "manifest.json",
        dict(
            sources=entries,
            teacher=digest(teacher_path),
            audit=digest(audit_path),
            samples=digest(dataset),
            frames=sum(lengths),
            independent_test_used=False,
        ),
    )


class RecordingBatches:
    def __init__(self, directory, device, seed):
        manifest = read(directory / "manifest.json")
        path = directory / "samples.pt"
        if digest(path) != manifest["samples"]:
            raise ValueError("Supervised examples changed")
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.features = data["features"].to(device)
        self.targets = data["target"].to(device)
        self.lengths = data["lengths"].to(device)
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.keys = [r["key"] for r in manifest["sources"]]
        if (
            data["lengths"].tolist() != [r["frames"] for r in manifest["sources"]]
            or min(data["lengths"].tolist()) < 1
            or len(set(self.keys)) != len(self.keys)
            or manifest["frames"] != len(self.features)
            or len(self.targets) != int(data["lengths"].sum())
            or len(self.features) != len(self.targets)
        ):
            raise ValueError("Invalid demonstration boundaries")
        self.rng = torch.Generator(device=device).manual_seed(seed)

    def draw(self, per_source):
        if per_source < 1:
            raise ValueError("Each source requires at least one example")
        u = torch.rand((len(self.keys), per_source), device=self.features.device, generator=self.rng)
        idx = (self.starts[:, None] + (u * self.lengths[:, None]).long()).flatten()
        return self.features[idx], self.targets[idx]

    def draw_across_recordings(self, total):
        """Draw recording IDs uniformly, then one local frame per draw."""
        if total < 1:
            raise ValueError("At least one additional frame is required")
        device = self.features.device
        sources = torch.randint(len(self.keys), (total,), device=device, generator=self.rng)
        u = torch.rand(total, device=device, generator=self.rng)
        idx = self.starts[sources] + (u * self.lengths[sources]).long()
        return self.features[idx], self.targets[idx], sources


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit-path", "capture-path", "teacher-path", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(p.parse_args()))
