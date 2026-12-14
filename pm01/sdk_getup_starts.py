"""Measure stationary floor starts on named training recordings in the official EDU SDK."""

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch

from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.paths import digest, read, write
from pm01.plant import advance
from pm01.prepare_sdk_getup import robot


def source_weights(rows):
    """Draw a support region, a person in that region, and one of their recordings uniformly."""
    people = {(r["region"], r["subject"]) for r in rows}
    subjects = Counter(group for group, _ in people)
    records = Counter((r["region"], r["subject"]) for r in rows)
    return np.array(
        [1 / (len(subjects) * subjects[r["region"]] * records[r["region"], r["subject"]]) for r in rows]
    )


def load_probe(sdk, ref, seed):
    sdk.reset_ref = ref
    sdk.seed = seed
    data = sdk.init(ref)
    qpos = data.qpos.copy()
    if np.any(data.qvel):
        raise RuntimeError("Expected a stationary start")
    regions = set(sdk.floor_bodies(data)) - sdk.feet
    samples = [sdk.nonfoot_load(data)]
    action = ((data.qpos[sdk.q] - sdk.offset) / sdk.scale).clip(-20, 20)
    for _ in range(6):
        advance(sdk, data, action, deque())
        samples.append(sdk.nonfoot_load(data))
        regions.update(sdk.floor_bodies(data) - sdk.feet)
    peak = max(samples, key=lambda x: sum(x.values()))
    case = dict(
        floor_start=bool(sdk.initial_height < 0.45 and regions),
        early_peak_nonfoot_load_n={sdk.m.body(b).name: float(force) for b, force in peak.items()},
        early_peak_nonfoot_weight_fraction=float(sum(peak.values()) / sdk.weight_n),
    )
    return qpos, dict(seed=seed, height_m=sdk.initial_height, regions=loaded_regions(case), **case)


@torch.inference_mode()
def prepare(panel, roll_panel, dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "bank.json").exists():
        raise FileExistsError(output / "bank.json")
    torch.set_num_threads(1)
    orig = read(roll_panel)["motions"]
    spec = read(dataset)
    if spec["independent_test_used"] or spec["roll_panel"] != digest(roll_panel):
        raise ValueError("Original training panel mismatch")
    excluded = set(spec["excluded"]) | {r["subject"] for r in orig}
    blocked_sources = {r["source"] for r in orig}
    rows = []
    for r in read(panel)["motions"]:
        if r["split"] != "train" or r["family"] != "floor":
            raise ValueError("Expected an exclusively training panel")
        if r["subject"] in excluded or r["source"] in blocked_sources or "mirror_of" in r or "donor_source" in r:
            continue
        if not r["source"].endswith("__" + r["subject"] + ".csv") or r.get("paired_conditions", 0) < 1:
            raise ValueError("Missing original training source or physical audit " + r["key"])
        if 2 * r["paired_loaded"] >= r["paired_conditions"]:
            rows.append(r)
    cfg = settings()
    sdk = robot(cfg)
    refs = load_floor_references(cfg, rows)
    options = defaultdict(list)
    results = {}
    sources_for_region = defaultdict(set)
    for r in sorted(rows, key=lambda x: x["key"]):
        k = r["key"]
        trials = {}
        for tick in (0, 5, 10, 15, 20):
            if tick >= len(refs[k]["future"]):
                continue
            pose = {field: value[tick : tick + 1] for field, value in refs[k].items()}
            cs = [load_probe(sdk, pose, seed) for seed in (0, 94321, 94322)]
            probes = [c for _, c in cs]
            trials[str(tick)] = probes
            for region in sorted(probes[0]["regions"]):
                valid = sum(region in c["regions"] for c in probes)
                if valid >= 2:
                    sources_for_region[region].add(r["source"])
                    options[r["source"]].append((region, valid, tick, k, cs[0][0]))
        results[k] = dict(
            poses=trials,
            subject=r["subject"],
            source=r["source"],
            reference_region=r["target_support"],
            sha256=r["sha256"],
            path=r["path"],
        )
    accepted = []
    poses = []
    for source, choices in sorted(options.items()):
        # Keep one start per recording. Prefer the measured support available in fewer recordings.
        region, _, tick, k, q = min(
            choices, key=lambda z: (len(sources_for_region[z[0]]), -z[1], z[2], z[3], z[0])
        )
        accepted.append(
            dict(
                key=k,
                subject=results[k]["subject"],
                source=source,
                sha256=results[k]["sha256"],
                region=region,
                tick=tick,
            )
        )
        poses.append(q)
    if len({r["subject"] for r in accepted}) < 2 or "shoulder" not in {r["region"] for r in accepted}:
        raise ValueError("No diverse measured shoulder support in the training bank")
    np.savez_compressed(
        output / "bank.npz", qpos=np.stack(poses), weights=source_weights(accepted), names=sdk.names
    )
    write(
        output / "bank.json",
        dict(
            dataset=spec["dataset"],
            panel=digest(panel),
            roll_panel=digest(roll_panel),
            excluded=sorted(excluded),
            train_only=True,
            independent_test_used=False,
            bank=digest(output / "bank.npz"),
            candidates=results,
            rows=accepted,
        ),
    )


class FloorStarts:
    def __init__(self, folder, dataset, sdk, envs):
        s = read(folder / "bank.json")
        if (
            not s["train_only"]
            or s["independent_test_used"]
            or s["dataset"] != dataset
            or s["bank"] != digest(folder / "bank.npz")
        ):
            raise ValueError("Unverified floor start bank")
        self.rows = s["rows"]
        with np.load(folder / "bank.npz", allow_pickle=False) as f:
            self.qpos, self.weights = f["qpos"], f["weights"]
            if (
                f["names"].tolist() != sdk.names
                or self.qpos.shape != (len(self.rows), sdk.m.nq)
                or not np.isfinite(self.qpos).all()
            ):
                raise ValueError("Floor bank state layout mismatch")
        np.testing.assert_allclose(self.weights, source_weights(self.rows))
        self.rng = np.random.default_rng(831447)
        self.ids = np.full(envs, -1, int)
        self.draws = np.zeros(len(self.rows), int)
        self.frames = np.zeros_like(self.draws)
        self.loaded = np.zeros_like(self.draws)
        self.early = np.zeros_like(self.draws)

    def choose(self, i, group, original):
        self.ids[i] = -1
        if group == "roll" and self.rng.random() < 0.5:
            j = self.rng.choice(len(self.rows), p=self.weights)
            self.ids[i] = j
            self.draws[j] += 1
            return self.qpos[j].copy()
        return original

    def observe(self, raw, age):
        selected = self.ids >= 0
        np.add.at(self.frames, self.ids[selected], 1)
        first = selected & (age < 6)
        np.add.at(self.early, self.ids[first], 1)
        loaded = first & ((raw[:, 81] >= 0.10) | (raw[:, 83] >= 0.10))
        np.add.at(self.loaded, self.ids[loaded], 1)

    def metrics(self):
        return {
            r["key"]: dict(
                draws=int(self.draws[i]),
                frames=int(self.frames[i]),
                first_six=int(self.early[i]),
                arm_or_trunk_loaded=int(self.loaded[i]),
            )
            for i, r in enumerate(self.rows)
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("panel", "roll-panel", "dataset", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
