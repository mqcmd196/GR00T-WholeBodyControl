"""Forecast the final six local SMPL poses of a 60 ms PICO SIM input horizon."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from pm01.modalities import human_recording
from pm01.paths import CONFIG, digest, read, write

LAGS = (1, 3, 6, 10)
HORIZON = 6


def differences(poses, t):
    return np.concatenate(
        [(poses[t] - poses[np.maximum(t - lag, 0)]).reshape(len(t), 72) / lag for lag in LAGS], axis=1
    )


class PoseForecast:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.weights = f["weights"]
            if (
                int(f["lookahead"]) != 3
                or int(f["fps"]) != 50
                or tuple(f["lags"]) != LAGS
                or self.weights.shape != (72 * len(LAGS), 72 * HORIZON)
                or not np.isfinite(self.weights).all()
            ):
                raise ValueError("Incompatible SMPL pose predictor")

    def predict(self, history):
        poses = np.asarray(history, dtype=np.float32)
        if not 1 <= len(poses) <= 11 or poses.shape[1:] != (24, 3):
            raise ValueError("Supply up to eleven measured SMPL-24 poses")
        x = differences(poses, np.array([len(poses) - 1]))
        delta = (x @ self.weights).reshape(HORIZON, 24, 3)
        maximum = 0.06 * np.arange(1, HORIZON + 1)[:, None, None]
        delta *= np.minimum(1.0, maximum / np.maximum(1e-8, np.linalg.norm(delta, axis=-1, keepdims=True)))
        return poses[-1] + delta


class AdaptivePoseForecast(PoseForecast):
    """Weight two forecasts by their recent errors on poses already measured at this tick."""

    history_frames = 25
    # Pelvis/trunk/head, left arm, right arm, left leg, right leg in SMPL-24 order.
    regions = ((0, 3, 6, 9, 12, 15), (13, 16, 18, 20, 22), (14, 17, 19, 21, 23), (1, 4, 7, 10), (2, 5, 8, 11))

    def predict(self, history):
        poses = np.asarray(history, dtype=np.float32)
        if not 1 <= len(poses) <= self.history_frames or poses.shape[1:] != (24, 3):
            raise ValueError("Supply measured SMPL-24 history from the 50 Hz input")
        now = len(poses) - 1
        # A complete past forecast can be scored only after receiving its sixth target frame.
        ends = np.r_[np.arange(max(1, now - HORIZON - 7), max(1, now - HORIZON + 1)), now]
        ridge = (differences(poses, ends) @ self.weights).reshape(-1, HORIZON, 24, 3)
        cap = 0.06 * np.arange(1, HORIZON + 1)[:, None, None]
        ridge *= np.minimum(1, cap / np.maximum(1e-8, np.linalg.norm(ridge, axis=-1, keepdims=True)))
        speed = poses[ends] - poses[np.maximum(ends - 1, 0)]
        speed *= np.minimum(1, 0.06 / np.maximum(1e-8, np.linalg.norm(speed, axis=-1, keepdims=True)))
        times = 3 * (1 - np.exp(-np.arange(1, HORIZON + 1) / 3))
        damped = speed[:, None] * times[None, :, None, None]
        delta = ridge - damped
        prediction = damped[-1].copy()
        previous = ends[:-1]
        if len(previous):
            true_delta = poses[previous[:, None] + np.arange(1, HORIZON + 1)] - poses[previous, None]
            error = true_delta - damped[:-1]
            for region in self.regions:
                step = delta[:-1, :, region, :]
                # One millimetre RMS of uncertainty favours the damped estimate near rest.
                alpha = np.mean(step * error[:, :, region, :]) / (np.mean(step**2) + 1e-6)
                prediction[:, region] += np.clip(alpha, 0.0, 1.0) * delta[-1][:, region]
        return (poses[-1] + prediction).astype(np.float32)


def samples(spec):
    idx, path = spec
    p, _ = human_recording(path)
    if len(p) < 18 or not np.isfinite(p).all():
        raise ValueError(f"Invalid 50 Hz training clip {path.name}")
    ticks = np.random.default_rng(601803 + idx).choice(
        np.arange(10, len(p) - HORIZON), min(32, len(p) - 16), replace=False
    )
    label = (p[ticks[:, None] + np.arange(1, HORIZON + 1)] - p[ticks, None]).reshape(len(ticks), -1)
    return differences(p, ticks), label, path.stem, digest(path)


def train(a):
    paired = read(a.pairs / "manifest.json")
    if paired["held_hash_overlap"] != 0:
        raise ValueError("Tracker split contains held recordings")
    with (CONFIG / "motions.tsv").open() as f:
        catalog = {r["key"]: r for r in csv.DictReader(f, delimiter="\t")}
    held = set(paired["held_subjects"])
    reserved = read(a.reserve)["recordings"]
    if set(r["subject"] for r in reserved) - held:
        raise ValueError("Reserved people differ from training split")
    candidates = [a.smpl_dir / (k + ".pkl") for k in paired["keys"]]
    if any(catalog[p.stem]["split"] != "train" or catalog[p.stem]["subject"] in held for p in candidates):
        raise ValueError("Training recordings include a held person")
    excluded = [a.smpl_dir / (r["key"] + ".pkl") for r in [*catalog.values(), *reserved] if r["subject"] in held]
    forbidden = {digest(f) for f in set(excluded) if f.is_file()}
    files = [f for f in candidates if f.is_file()]
    if not files:
        raise ValueError("No paired SMPL training files found")
    xx = np.zeros((288, 288))
    xy = np.zeros((288, 432))
    hashes = {}
    n = 0
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as ex:
        pending_x = []
        pending_y = []
        for i, (x, y, key, sha) in enumerate(ex.map(samples, enumerate(files), chunksize=8)):
            if sha in forbidden:
                raise ValueError("SMPL file matches held data: " + key)
            hashes[key] = sha
            pending_x.append(x)
            pending_y.append(y)
            if len(pending_x) == 48 or i == len(files) - 1:
                x = np.concatenate(pending_x).astype("d")
                y = np.concatenate(pending_y).astype("d")
                xx += x.T @ x
                xy += x.T @ y
                n += len(x)
                pending_x.clear()
                pending_y.clear()
    # Preserve an exactly stationary measured pose. Regularize each input by its training energy.
    regularization = 0.02 * np.maximum(np.diag(xx), 1e-8)
    weights = np.linalg.solve(xx + np.diag(regularization), xy).astype("f")
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite predictor")
    a.output.mkdir(exist_ok=False, parents=True)
    f = a.output / "forecast.npz"
    np.savez_compressed(f, lookahead=3, fps=50, lags=LAGS, weights=weights)
    write(
        a.output / "training.json",
        dict(
            recordings=hashes,
            missing=len(candidates) - len(files),
            frames=n,
            people=len({catalog[f.stem]["subject"] for f in files}),
            held_people=sorted(held),
            held_hash_overlap=0,
            paired_manifest=digest(a.pairs / "manifest.json"),
            reserve=digest(a.reserve),
            weights=digest(f),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pairs", "smpl-dir", "reserve", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.workers < 1:
        p.error("Positive CPU worker count required")
    train(a)
