"""Use training-only neighbours to supplement a three-tracker estimate of PM01 leg and pelvis motion."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from pm01.headset_reference import ReferenceFit
from pm01.paths import digest, read, write


class RetrievedReference(nn.Module):
    command = staticmethod(ReferenceFit.command)

    def __init__(self, parent, state):
        super().__init__()
        self.parent = parent.eval()
        self.projection = state["projection"]
        self.bank = state["descriptors"].numpy()
        self.tree = cKDTree(self.bank, leafsize=24)
        self.targets = state["targets"].numpy()
        self.groups = state["groups"].numpy()
        self.edges = state["edges"].numpy()
        self.mix = state["mix"].numpy()
        self.columns = np.flatnonzero(self.groups >= 0)

    def neighbours(self, x):
        query = (((x - self.parent.x_mean) / self.parent.x_scale).clamp(-8, 8) @ self.projection).detach().numpy()
        dist, idx = self.tree.query(query, k=6, eps=0.15)
        weights = 1 / (dist**2 + 0.001) ** 2
        weights /= weights.sum(axis=1, keepdims=True)
        return np.einsum("nk,nkhd->nhd", weights, self.targets[idx], optimize=True).astype("f"), dist[:, 0]

    def forward(self, x):
        prediction = self.parent(x).reshape(-1, 10, 63).clone()
        batch = 128
        for lo in range(0, len(x), batch):
            chunk = prediction[lo : lo + batch]
            target, dist = self.neighbours(x[lo : lo + batch])
            blend = self.mix[np.searchsorted(self.edges, dist)][:, self.groups[self.columns]]
            y = chunk[:, :, self.columns]
            chunk[:, :, self.columns] = y + torch.from_numpy(blend[:, None]) * (torch.from_numpy(target) - y)
        return prediction.reshape(-1, 630)


@torch.inference_mode()
def fit(a):
    from pm01.headset_reference import load

    torch.set_num_threads(2)
    info = read(a.pairs / "manifest.json")
    n = info["frames"]
    x = np.load(a.pairs / "x.npy", mmap_mode="r")[:n]
    y = np.load(a.pairs / "y.npy", mmap_mode="r")[:n].reshape(n, 10, 63)
    chunks = info.get("clip_offsets")
    if chunks is None:
        if n != 96 * len(info["keys"]):
            raise ValueError("Need the sampled frame count for each clip")
        chunks = np.arange(len(info["keys"]) + 1) * 96
    rng = np.random.default_rng(36810)
    people = np.asarray([k.rsplit("__", 1)[-1] for k in info["keys"]])
    reserved = set(rng.permutation(np.unique(people))[:24])
    is_cal = np.repeat([p in reserved for p in people], np.diff(chunks))
    bank = rng.choice(np.flatnonzero(~is_cal), min(150000, int((~is_cal).sum())), replace=False)
    validation = rng.choice(np.flatnonzero(is_cal), min(10000, int(is_cal.sum())), replace=False)
    parent = load(a.parent)
    xn = ((torch.from_numpy(x[bank]) - parent.x_mean) / parent.x_scale).clamp(-8, 8)
    # Whiten only partially to keep noisy velocity dimensions from dominating tracker proximity.
    eig, axes = torch.linalg.eigh((xn.T @ xn) / len(xn))
    proj = (axes[:, -22:] / eig[-22:].clamp_min(0.01).pow(0.25)).contiguous()
    legs = [
        i for i, name in enumerate(info["order"]) if name.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))
    ]
    if len(legs) != 12:
        raise ValueError("Expected all PM01 leg joints")
    group = np.full(63, -1)
    group[legs] = 0
    group[np.asarray(legs) + 24] = 1
    group[48:54] = 2
    group[54:] = 3
    cols = np.flatnonzero(group >= 0)
    state = dict(
        format="pm01-tracker-retrieval-v1",
        order=info["order"],
        model=parent.state_dict(),
        projection=proj,
        descriptors=(xn @ proj).contiguous(),
        targets=torch.from_numpy(y[bank][:, :, cols].astype("float16")),
        groups=torch.from_numpy(group),
        edges=torch.empty(0),
        mix=torch.zeros((1, 4)),
    )
    model = RetrievedReference(parent, state)
    distances = []
    cross = []
    norm = []
    scale = parent.y_scale.reshape(10, 63).numpy()[:, cols]
    for lo in range(0, len(validation), 128):
        ix = validation[lo : lo + 128]
        xx = torch.from_numpy(x[ix])
        predicted = parent(xx).reshape(-1, 10, 63).numpy()[:, :, cols]
        alt, dist = model.neighbours(xx)
        dx = (alt - predicted) / scale
        residual = (y[ix][:, :, cols] - predicted) / scale
        distances.append(dist)
        cross.append(np.column_stack([(dx * residual)[:, :, group[cols] == g].mean((1, 2)) for g in range(4)]))
        norm.append(np.column_stack([(dx**2)[:, :, group[cols] == g].mean((1, 2)) for g in range(4)]))
    distances = np.concatenate(distances)
    cross, norm = np.concatenate(cross), np.concatenate(norm)
    edges = np.quantile(distances, [0.25, 0.5, 0.75, 0.99])
    bins = np.searchsorted(edges, distances)
    mix = np.stack([cross[bins == b].sum(0) / norm[bins == b].sum(0).clip(1e-12) for b in range(5)]).clip(0, 1)
    mix[-1] = 0
    state.update(edges=torch.tensor(edges), mix=torch.tensor(mix, dtype=torch.float32))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(a.output)
    write(
        a.output.with_suffix(".json"),
        dict(
            parent_sha256=digest(a.parent),
            weights_sha256=digest(a.output),
            indexed_frames=len(bank),
            calibration_frames=len(validation),
            indexed_subjects=len(set(people) - reserved),
            calibration_subjects=sorted(reserved),
            distance_edges=edges.tolist(),
            mix=mix.tolist(),
            groups=["leg_angles", "leg_velocities", "pelvis_orientation", "root_trajectory"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pairs", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    fit(p.parse_args())
