"""Learn a leg-reference correction from the tracked person's motion and the simulated robot's measured state."""

import argparse
from pathlib import Path
import tempfile

import joblib
import numpy as np
import torch
from torch import nn

from pm01.evaluate import SDKWalk, build_references, settings
from pm01.headset_reference import ReferenceFit, load
from pm01.paths import CONFIG, digest, read, write


class LegFeedback(nn.Module):
    def __init__(self, parent, state):
        super().__init__()
        self.parent = parent
        self.offsets = parent.offsets
        self.ankles = parent.ankles
        self.legs = [
            i for i, n in enumerate(state["order"]) if n.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))
        ]
        if len(self.legs) != 12 or self.ankles or self.offsets[-1] != 3:
            raise ValueError("Expected the 60 ms three-tracker PM01 model")
        self.cols = self.legs + [24 + i for i in self.legs]
        for key in ("offset", "center", "scale", "weights", "bias", "limit"):
            self.register_buffer(key, state[key])

    def forward(self, sensors):
        return self.parent(sensors)

    @staticmethod
    def inputs(p, prop, legs, offset):
        # These named blocks follow SDKWalk.observations. Each frame has 24 joints in actor order.
        history = prop.reshape(-1, 780)
        q = history[:, 30:270].reshape(-1, 10, 24)[:, :, legs] + offset[legs]
        dq = history[:, 270:510].reshape(-1, 10, 24)[:, :, legs]
        ref = p.reshape(-1, 10, 63)
        leg = ref[:, :, legs]
        vel = ref[:, :, [24 + i for i in legs]]
        return torch.cat(
            [
                q[:, -1] - leg[:, 0],
                q[:, -1] - q[:, 0],
                dq[:, -1],
                dq.mean(1),
                leg[:, 0],
                leg[:, -1] - leg[:, 0],
                vel[:, 0],
                history[:, -3:],
            ],
            1,
        )

    def corrected(self, p, prop):
        pred = p.reshape(-1, 10, 63).clone()
        x = self.inputs(pred, prop, self.legs, self.offset)
        residual = ((x - self.center) / self.scale).clamp(-5, 5) @ self.weights + self.bias
        pred[:, :, self.cols] += residual.reshape(-1, 10, 24).clamp(-self.limit, self.limit)
        return pred

    def command(self, prediction, yaw, base, prop, actor):
        return ReferenceFit.command(self.corrected(prediction, prop), yaw, base, prop, actor)


@torch.inference_mode()
def fit(args):
    torch.set_num_threads(1)
    bank = read(args.states / "complete.json")
    pairs = read(args.pairs_manifest)
    if (
        digest(args.pairs_manifest) != bank["pairs"]
        or digest(args.library) != pairs["source_sha256"]
        or pairs["held_hash_overlap"]
        or digest(args.parent) != bank["three"]
        or digest(CONFIG / "motions.tsv") != bank["catalog"]
    ):
        raise ValueError("The paired robot observations and training motions must share their original inputs")
    rows = [r for r in bank["rows"] if "3" in r]
    if set(r["key"] for r in rows) - set(pairs["keys"]) or set(r["subject"] for r in rows) & set(
        pairs["held_subjects"]
    ):
        raise ValueError("Unexpected motion or held person in the training states")
    cfg = settings()
    sdk = SDKWalk(cfg)
    legs = [i for i, n in enumerate(sdk.names) if n.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))]
    cols = legs + [24 + i for i in legs]
    offset = torch.from_numpy(sdk.offset).float()
    lib = joblib.load(args.library, mmap_mode="r")
    parent = load(args.parent)
    args.output.mkdir(exist_ok=False, parents=True)
    people = sorted({r["subject"] for r in rows})
    reserved = set(np.random.default_rng(8751).permutation(people)[::4])
    write(
        args.output / "protocol.json",
        dict(
            bank=digest(args.states / "complete.json"),
            pairs=bank["pairs"],
            parent=bank["three"],
            calibration_people=sorted(reserved),
            fit_people=sorted(set(people) - reserved),
            criterion="Improve held training-person leg angle and velocity MSE; then check development and two "
            "validation person groups in closed-loop SDK. Keep the deployed adapter unless all three improve.",
            preview_ms=60,
            independent_test_used=False,
        ),
    )
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), {r["key"]: lib[r["key"]] for r in rows})
    features, labels, calibration = [], [], []
    for row in rows:
        sample = row["3"]
        path = args.states / sample["file"]
        if digest(path) != sample["sha256"]:
            raise ValueError("Changed training observations for " + row["key"])
        ref = refs[row["key"]]
        with np.load(path, allow_pickle=False) as z:
            p = parent(torch.from_numpy(z["sensors"])).reshape(-1, 10, 63)
            x = LegFeedback.inputs(p, torch.from_numpy(z["proprio"]), legs, offset)
        # Collect.at samples every third frame up to the first physical failure.
        seq = np.arange(len(x)) * 3
        if len(seq) != sample["frames"] or seq[-1] >= len(ref["future"]):
            raise ValueError("Training sample time mismatch")
        idx = ref["future"][seq]
        truth = np.concatenate((ref["dof_pos"][idx][:, :, legs], ref["dof_vel"][idx][:, :, legs]), axis=2)
        features.append(x)
        labels.append(torch.from_numpy(truth).float() - p[:, :, cols])
        calibration.extend([row["subject"] in reserved] * len(x))
    x, y = torch.cat(features), torch.cat(labels)
    cal = torch.tensor(calibration)
    center, scale = x[~cal].mean(0), x[~cal].std(0).clamp(min=0.025)
    design = ((x - center) / scale).clamp(-5, 5)
    train = design[~cal].double()
    target = y[~cal].flatten(1).double()
    mu = train.mean(0)
    train -= mu
    gram = train.T @ train
    gram.diagonal().add_(0.03 * len(train))
    weights = torch.linalg.solve(gram, train.T @ (target - target.mean(0)))
    bias = (target.mean(0) - mu @ weights).float()
    weights = weights.float()
    limit = torch.quantile(y[~cal].abs().reshape(-1, 24), 0.9, dim=0)
    delta = (design[cal] @ weights + bias).reshape(-1, 10, 24).clamp(-limit, limit)
    scores = [err.square().mean((0, 1)).reshape(2, 12).mean(1).tolist() for err in (y[cal], y[cal] - delta)]
    dest = args.output / "feedback.pt"
    torch.save(
        dict(
            format="pm01-tracker-leg-feedback-v1",
            parent=torch.load(args.parent, weights_only=True, map_location="cpu"),
            order=list(sdk.names),
            parent_sha256=bank["three"],
            offset=offset,
            center=center,
            scale=scale,
            weights=weights,
            bias=bias,
            limit=limit,
        ),
        dest,
    )
    write(
        args.output / "fit.json",
        dict(
            frames=[int((~cal).sum()), int(cal.sum())],
            leg_position_velocity_mse=scores,
            advance=all(b < a for a, b in zip(*scores)),
            weights_sha256=digest(dest),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "states", "pairs-manifest", "library", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    fit(parser.parse_args())
