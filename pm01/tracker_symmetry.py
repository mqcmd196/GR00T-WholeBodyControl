"""Reconcile the two sides of a short-buffer tracker estimate using the official EDU joint axes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pm01.directional_commands import mirror_stride
from pm01.evaluate import SDKWalk, settings
from pm01.headset_reference import ReferenceFit
from pm01.paths import digest


def mirror_sensors(x, ankles):
    width = 49 if ankles else 31
    frames = x.reshape(len(x), -1, width)
    reflected = frames.clone()
    pos = x.new_tensor([1, -1, 1])
    # First two columns of M R M, M = diag(1, -1, 1), flattened row-major.
    axes = x.new_tensor([1, -1, -1, 1, 1, -1])
    mirrored_order = [1, 0, 2]
    for start, n, sign, order in [(0, 3, pos, mirrored_order), (9, 3, axes, mirrored_order)] + (
        [(31, 2, pos, [1, 0]), (37, 2, axes, [1, 0])] if ankles else []
    ):
        block = frames[..., start : start + n * len(sign)].unflatten(-1, (n, len(sign)))
        reflected[..., start : start + n * len(sign)] = (block[..., order, :] * sign).flatten(-2)
    reflected[..., 27:30] *= pos
    reflected[..., 30] *= -1
    return reflected.flatten(1)


class SymmetricReference(nn.Module):
    command = staticmethod(ReferenceFit.command)

    def __init__(self, parent, state):
        super().__init__()
        self.parent = parent
        self.ankles = parent.ankles
        self.offsets = parent.offsets
        if self.offsets[-1] != 3:
            raise ValueError("Expected three frames of tracker preview")
        self.register_buffer("matrix", state["mirror_joints"])
        legs = [
            i for i, n in enumerate(state["order"]) if n.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))
        ]
        self.columns = sorted(set(range(24)) - set(legs)) if self.ankles else legs
        if len(self.columns) != 12:
            raise ValueError("Expected the twelve named leg joints")
        if self.matrix.shape != (24, 24) or not torch.equal(self.matrix @ self.matrix, torch.eye(24)):
            raise ValueError("Invalid left/right reflection")

    def forward(self, x):
        p = self.parent(x).reshape(-1, 10, 63).clone()
        opposite = self.parent(mirror_sensors(x, self.ankles)).reshape(-1, 10, 63)
        for start in (0, 24):
            q = opposite[..., start : start + 24] @ self.matrix
            ix = [i + start for i in self.columns]
            p[..., ix] = 0.5 * (p[..., ix] + q[..., self.columns])
        return p.flatten(1)


def prepare(parent, output):
    from pm01.headset_reference import load

    sdk = SDKWalk(settings())
    poses = np.zeros((24, 31))
    poses[:, 3] = 1
    poses[:, 7:] = np.eye(24)
    matrix = torch.from_numpy(mirror_stride(poses, sdk)[:, 7:]).float()
    state = dict(
        format="pm01-tracker-symmetry-v1",
        order=sdk.names,
        mirror_joints=matrix,
        parent=torch.load(parent, weights_only=True, map_location="cpu"),
        parent_sha256=digest(parent),
    )
    SymmetricReference(load(parent), state)
    if output.exists():
        raise FileExistsError(output)
    torch.save(state, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    prepare(a.parent, a.output)
