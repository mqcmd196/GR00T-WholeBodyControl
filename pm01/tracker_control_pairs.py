"""Collect tracker-conditioned SONIC states and paired exact-reference actions in PM01 SIM."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.bones_retarget import G1_XML, load_csv
from pm01.evaluate import SDKWalk, build_references, settings, simulate
from pm01.headset_reference import ReferenceFit, features, head_yaw, load, tracker_recording
from pm01.modalities import load_actor
from pm01.paths import CONFIG, SDK, digest, read, write


class Collect:
    def __init__(self, adapter, inputs, headings, limit):
        self.adapter = adapter
        self.inputs = torch.from_numpy(inputs)
        self.predictions = adapter(self.inputs)
        self.headings = headings
        self.limit = limit
        self.samples = []

    def at(self, obs, ref, t, data, sdk):
        i = min(t, len(self.headings) - 1)
        actual = ReferenceFit.command(
            self.predictions[i], self.headings[i], data.xquat[sdk.base], obs["actor_obs"], actor
        )
        if t % 3 == 0 and t < self.limit:
            # Label the same observed body state and action history as the student; the
            # exact command is available only when collecting simulated training data.
            rotation = Rotation.from_quat(data.xquat[sdk.base], scalar_first=True).inv() * Rotation.from_euler(
                "z", self.headings[i]
            )
            self.samples.append(
                (
                    self.inputs[i].numpy(),
                    obs["actor_obs"].view(-1).numpy(),
                    rotation.as_matrix().astype("f"),
                    actor(obs).view(-1).numpy(),
                    actual.view(-1).numpy(),
                )
            )
        return actual


@torch.inference_mode()
def collect(task):
    idx, row = task
    path = args.bones / row["source"]
    if digest(path) != row["sha256"]:
        raise ValueError("Changed training sensor recording " + row["key"])
    q = load_csv(path, gnames)[0]
    ref = refs[row["key"]]
    n = len(ref["future"])
    if len(q) < n - 2 or abs(n - len(q)) > 2:
        raise ValueError("Invalid training pair " + row["key"])
    xyz, rot = tracker_recording(q[:n], g1, ankles=True)
    headings = head_yaw(rot[:, 2])
    sdk = SDKWalk(cfg)
    ms = (0, 20, 40)[idx % 3]
    gain = ("nominal", "sdk")[idx % 2]
    if gain == "sdk":
        sdk.kd = sdk.kd.clip(*clamp)
    expert = simulate(sdk, cfg, actor, ref, ms // 20)
    result = dict(
        key=row["key"],
        subject=row["subject"],
        delay_ms=ms,
        damping=gain,
        exact_reference_s=expert["survival_s"],
        exact_completed=expert["completed"],
    )
    if expert["survival_s"] < 2.0:
        return result
    valid = np.ones((len(xyz), 2), dtype=bool)
    if idx % 4 < 2:
        for side, start in enumerate((len(xyz) // 4, len(xyz) // 2)):
            valid[start : start + 20, side] = False
    for count, adapter in adapters.items():
        sensors = features(xyz[:, :count], rot[:, :count], adapter.offsets, valid if count == 5 else None)
        policy = Collect(adapter, sensors, headings, round(expert["survival_s"] * 50))
        sim = simulate(sdk, cfg, policy, ref, ms // 20)
        if not policy.samples:
            raise ValueError("Missing observed states")
        f = args.output / f"clip-{idx}-{count}.npz"
        fields = ("sensors", "proprio", "rotation", "exact_action", "tracker_action")
        values = dict(zip(fields, map(np.stack, zip(*policy.samples, strict=True)), strict=True))
        if any(not np.isfinite(v).all() for v in values.values()):
            raise ValueError("Nonfinite training sample")
        np.savez_compressed(f, **values)
        result[str(count)] = dict(
            file=f.name,
            sha256=digest(f),
            frames=len(policy.samples),
            survival_s=sim["survival_s"],
            same_state_action_mse=float(np.square(values["exact_action"] - values["tracker_action"]).mean()),
        )
    return result


def run(a):
    global args, cfg, actor, g1, gnames, clamp, refs, adapters
    args = a
    torch.set_num_threads(1)
    cfg = settings()
    actor = load_actor(a.policy)
    adapters = {3: load(a.three), 5: load(a.five)}
    if any(bool(count == 5) != v.ankles or v.offsets[-1] != 3 for count, v in adapters.items()):
        raise ValueError("Expected short-buffer three- and five-point adapters")
    g1 = mujoco.MjModel.from_xml_path(str(G1_XML))
    gnames = [g1.joint(i).name for i in range(1, g1.njnt)]
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    pairs = read(a.pairs / "manifest.json")
    if pairs["source_sha256"] != digest(a.library) or pairs["held_hash_overlap"] != 0:
        raise ValueError("Different training library or overlap with held recordings")
    approved = set(pairs["keys"])
    with (CONFIG / "motions.tsv").open() as f:
        catalog = list(csv.DictReader(f, delimiter="\t"))
    held = {r["sha256"] for r in catalog if r["split"] != "train"}
    rows = sorted(
        [
            r
            for r in catalog
            if r["key"] in approved
            and r["split"] == "train"
            and r["subject"] not in pairs["held_subjects"]
            and r["sha256"] not in held
        ],
        key=lambda r: r["key"],
    )
    if len(rows) != len(approved) or len(rows) < a.clips:
        raise ValueError("Ambiguous training split or too few clips")
    indices = np.random.default_rng(694104).choice(len(rows), a.clips, replace=False)
    selected = [rows[i] for i in indices]
    data = joblib.load(a.library, mmap_mode="r")
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), {r["key"]: data[r["key"]] for r in selected})
    a.output.mkdir(exist_ok=False, parents=True)
    meta = dict(
        policy=digest(a.policy),
        three=digest(a.three),
        five=digest(a.five),
        pairs=digest(a.pairs / "manifest.json"),
        catalog=digest(CONFIG / "motions.tsv"),
        selected=[r["key"] for r in selected],
        workers=a.workers,
    )
    write(a.output / "plan.json", meta)
    out = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("fork")) as pool:
        for r in pool.map(collect, enumerate(selected)):
            out.append(r)
            if len(out) % 8 == 0:
                write(a.output / "progress.json", out)
    totals = {str(k): sum(row[str(k)]["frames"] for row in out if str(k) in row) for k in adapters}
    if min(totals.values()) < 100:
        raise ValueError("Insufficient observed training states")
    write(a.output / "complete.json", dict(**meta, rows=out, frames=totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "three", "five", "pairs", "bones", "library", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--clips", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if min(a.clips, a.workers) < 1:
        p.error("Require positive workers and clips")
    run(a)
