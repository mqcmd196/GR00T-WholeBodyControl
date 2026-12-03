"""Fit only the PM01 leg reference from a longer causal history of the headset and hands."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context
from pathlib import Path

import joblib
import mujoco
import numpy as np
import torch
from torch import nn

from pm01.bones_retarget import G1_XML, load_csv
from pm01.headset_reference import ReferenceFit, tracker_measurements, tracker_recording
from pm01.paths import ASSETS, CONFIG, digest, read, write

PAST = np.array([-82, -72, -62, -52, -42, -32])
BINS = 3


class LegHistory(nn.Module):
    command = staticmethod(ReferenceFit.command)

    def __init__(self, parent, state):
        super().__init__()
        if parent.ankles or parent.offsets[-1] != 3 or PAST[-1] >= parent.offsets[0]:
            raise ValueError("Expected a 60 ms three-tracker parent")
        self.parent = parent
        self.ankles = False
        self.offsets = np.r_[PAST, parent.offsets]
        self.columns = [
            i for i, n in enumerate(state["order"]) if n.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))
        ]
        if len(self.columns) != 12:
            raise ValueError("Expected twelve PM01 leg joints")
        self.columns += [24 + i for i in self.columns]
        for k in ("center", "scale", "projection", "phase", "coefficients", "intercept", "limits", "edges", "mix"):
            self.register_buffer(k, state[k])

    @staticmethod
    def inputs(x):
        frames = x.reshape(len(x), -1, 31)
        # Sagittal and lateral hand swing, head height/velocity, angular velocity and orientation axes.
        f = frames[..., [0, 1, 2, 3, 4, 5, 8, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]]
        rel = f[:, 1:] - f[:, :-1]
        return torch.cat((f.flatten(1), rel.flatten(1)), 1)

    @staticmethod
    def head_speed(x):
        v = x.reshape(len(x), -1, 31)[:, -6:, 27:29]
        return torch.linalg.vector_norm(v, dim=-1).mean(1)

    def forward(self, x):
        y = self.parent(x[:, len(PAST) * 31 :]).reshape(-1, 10, 63).clone()
        a = ((self.inputs(x) - self.center) / self.scale).clamp(-6, 6)
        phi = torch.cat((a, torch.cos(a @ self.projection + self.phase)), 1)
        resid = (phi @ self.coefficients + self.intercept).reshape(-1, 10, 24).clamp(-self.limits, self.limits)
        band = torch.bucketize(self.head_speed(x), self.edges)
        y[:, :, self.columns] += resid * self.mix[band, None, :]
        return y.flatten(1)


def pairs(task):
    idx, row = task
    path = bones / row["source"]
    if digest(path) != row["sha256"]:
        raise ValueError(f"Changed source for {row['key']}")
    raw = load_csv(path, g1_names)[0]
    q = motions[row["key"]]["dof"][:, dof_order]
    if abs(len(q) - len(raw)) > 2 or motions[row["key"]]["fps"] != 50:
        raise ValueError(f"Unpaired whole clip {row['key']}")
    count = min(len(q), len(raw))
    xyz, rot = tracker_recording(raw[:count], g1)
    observations, _ = tracker_measurements(xyz, rot)
    t = np.sort(np.random.default_rng(95172 + idx).choice(count, min(64, count), replace=False))
    x = observations[np.clip(t[:, None] + offsets, 0, count - 1)].reshape(len(t), -1)
    ix = np.minimum(t[:, None] + 5 * np.arange(10), count - 1)
    y = np.concatenate((q[ix], np.gradient(q, 0.02, axis=0)[ix]), axis=-1)
    return x, y.astype("f")


@torch.inference_mode()
def fit(a):
    from pm01.headset_reference import load

    global motions, bones, g1, g1_names, dof_order, offsets
    torch.set_num_threads(1)
    info = read(a.pairs_manifest)
    if digest(a.library) != info["source_sha256"] or info["held_hash_overlap"] != 0:
        raise ValueError("Expected the verified training library and its subject split")
    parent = load(a.parent)
    bones = a.bones
    if parent.ankles or parent.offsets[-1] != 3:
        raise ValueError("Expected three trackers at 60 ms")
    held = set(info["held_subjects"])
    keys = set(info["keys"])
    with (CONFIG / "motions.tsv").open() as f:
        catalog = list(csv.DictReader(f, delimiter="\t"))
    forbidden = {r["sha256"] for r in catalog if r["subject"] in held or r["split"] != "train"}
    rows = [
        r
        for r in catalog
        if r["key"] in keys
        and r["split"] == "train"
        and r["subject"] not in held
        and r["sha256"] not in forbidden
        and r["source"].endswith(".csv")
        and int(r["start_frame"]) == 0
    ]
    rng = np.random.default_rng(226154)
    subjects = sorted({r["subject"] for r in rows})
    calibration = set(rng.choice(subjects, min(32, len(subjects) // 4), replace=False))
    train = [r for r in rows if r["subject"] not in calibration]
    cal = [r for r in rows if r["subject"] in calibration]
    train = [train[i] for i in rng.choice(len(train), a.clips, replace=False)]
    cal = [cal[i] for i in rng.choice(len(cal), a.calibration_clips, replace=False)]
    a.output.mkdir(parents=True, exist_ok=False)
    write(
        a.output / "protocol.json",
        dict(
            parent=digest(a.parent),
            train=[r["key"] for r in train],
            calibration=[r["key"] for r in cal],
            train_people=sorted({r["subject"] for r in train}),
            calibration_people=sorted({r["subject"] for r in cal}),
            forbidden_people=sorted(held),
            pairs_manifest=digest(a.pairs_manifest),
            past_ticks=PAST.tolist(),
            preview_ms=60,
            criteria="Fit the 12 leg joint positions and velocities. Estimate shrinkage by head speed on "
            "separate training people. Require lower calibration error for both terms before SDK validation.",
            independent_test_used=False,
        ),
    )
    motions = joblib.load(a.library, mmap_mode="r")
    g1 = mujoco.MjModel.from_xml_path(str(G1_XML))
    g1_names = [g1.joint(i).name for i in range(1, g1.njnt)]
    ord24 = info["order"]
    names = read(ASSETS / "model.json")["joints_mujoco"]
    legs = [i for i, k in enumerate(ord24) if k.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))]
    dof_order = [names.index(ord24[i]) for i in legs]
    offsets = np.r_[PAST, parent.offsets]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool:
        sets = list(pool.map(pairs, enumerate(train + cal), chunksize=4))
    sizes = [sum(len(z[0]) for z in group) for group in (sets[: len(train)], sets[len(train) :])]
    x = torch.from_numpy(np.concatenate([z[0] for z in sets]))
    y = torch.from_numpy(np.concatenate([z[1] for z in sets]))
    cols = legs + [24 + i for i in legs]
    old = torch.cat([parent(v[:, len(PAST) * 31 :]).reshape(-1, 10, 63)[:, :, cols] for v in x.split(256)])
    residual = (y - old).flatten(1)
    n = sizes[0]
    features = LegHistory.inputs(x)
    center = features[:n].mean(0)
    scale = features[:n].std(0).clamp(min=0.035)
    a0 = ((features - center) / scale).clamp(-6, 6)
    dim = a0.shape[1]
    proj = torch.from_numpy(rng.standard_normal((dim, 256)).astype("f") / np.sqrt(np.float32(dim)))
    phase = torch.from_numpy(rng.uniform(-np.pi, np.pi, 256).astype("f"))
    design = torch.cat((a0, torch.cos(a0 @ proj + phase)), 1)
    mu = design[:n].mean(0)
    x0 = (design[:n] - mu).double()
    target = residual[:n].double()
    gram = x0.T @ x0
    gram.diagonal().add_(0.004 * n)
    coeff = torch.linalg.solve(gram, x0.T @ (target - target.mean(0))).float()
    bias = target.mean(0).float() - mu @ coeff
    limits = torch.quantile(residual[:n].abs().reshape(-1, 24), 0.95, dim=0).clamp(min=0.01)
    raw = (design[n:] @ coeff + bias).reshape(-1, 10, 24).clamp(-limits, limits)
    speed = LegHistory.head_speed(x)
    edges = torch.quantile(speed[:n], torch.tensor([1 / 3, 2 / 3]))
    bands = torch.bucketize(speed[n:], edges)
    mix = torch.zeros(BINS, 24)
    for k in range(BINS):
        used = bands == k
        if used.any():
            corr = raw[used]
            truth = (y - old)[n:][used]
            mix[k] = ((truth * corr).mean((0, 1)) / (corr.square().mean((0, 1)) + 1e-6)).clamp(0, 1)
    state = dict(
        format="pm01-tracker-leg-history-v1",
        order=ord24,
        parent=torch.load(a.parent, weights_only=True, map_location="cpu"),
        parent_sha256=digest(a.parent),
        center=center,
        scale=scale,
        projection=proj,
        phase=phase,
        coefficients=coeff,
        intercept=bias,
        limits=limits,
        edges=edges,
        mix=mix,
    )
    dest = a.output / "legs.pt"
    torch.save(state, dest)
    model = load(dest)
    pred = torch.cat([model(v).reshape(-1, 10, 63) for v in x[n:].split(256)])
    validation = pred[:, :, cols]
    all_parent = torch.cat([parent(v[:, len(PAST) * 31 :]).reshape(-1, 10, 63) for v in x[n:].split(256)])
    keep = sorted(set(range(63)) - set(cols))
    torch.testing.assert_close(pred[:, :, keep], all_parent[:, :, keep], atol=0, rtol=0)
    scores = [(z - y[n:]).square().mean((0, 1)).reshape(2, 12).mean(1).tolist() for z in (old[n:], validation)]
    write(
        a.output / "audit.json",
        dict(
            frames=sizes,
            leg_position_and_velocity_mse=scores,
            advance=all(b < a for a, b in zip(*scores)),
            sha256=digest(dest),
            held_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "pairs-manifest", "bones", "library", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--clips", type=int, default=640)
    parser.add_argument("--calibration-clips", type=int, default=128)
    args = parser.parse_args()
    if min(args.workers, args.clips, args.calibration_clips) < 1:
        parser.error("Positive worker and clip counts required")
    fit(args)
