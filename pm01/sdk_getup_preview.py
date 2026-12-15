"""Select a frozen SDK get-up teacher by simulating perturbed current states before acting."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pm01.eval_sdk_getup import StandCommand, evaluate
from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.sdk_getup_batch import SDKBatch, measurements
from pm01.sdk_getup_policy import Getup, sdk_action

HORIZON = 280
WINDOW = 100
COPIES = 4
# Two constant controllers and both orders of a once-only physical support transfer.
ROUTES = ((0, 0), (1, 1), (0, 1), (1, 0))


def support_transfer(loads):
    return (loads[..., 4] >= 0.30) & (loads[..., 1] + loads[..., 3] < 0.10)


def planning_starts(qpos, q_indices, limits):
    """Use the same two antithetic pairs for every teacher. Never alter the scored state."""
    rng = np.random.default_rng(558491)
    for direction in rng.uniform(-0.01, 0.01, (COPIES // 2, len(q_indices))):
        for sign in (1, -1):
            q = qpos.copy()
            # Retain any existing out-of-range joint excursion without increasing it.
            low, high = limits
            q[q_indices] += np.clip(
                sign * direction, np.minimum(low - q[q_indices], 0), np.maximum(high - q[q_indices], 0)
            )
            if np.array_equal(q, qpos):
                raise ValueError("Planning perturbation collapsed to the scored state")
            yield q


def ranks(stable, xy):
    """Rank the last two seconds across perturbed starts using physical balance and drift."""
    if (
        stable.shape != (WINDOW, len(ROUTES), COPIES)
        or xy.shape != (*stable.shape, 2)
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Incomplete planning window")
    counts = stable.sum(axis=0)
    drift = np.linalg.norm(xy - xy[:1], axis=-1).max(axis=0)
    ranks = [
        (int(((c == WINDOW) & (d <= 0.20)).sum()), int(c.min()), int(c.sum()), -float(d.max()))
        for c, d in zip(counts, drift, strict=True)
    ]
    return ranks, counts.tolist(), drift.tolist()


class Preview:
    def __init__(self, sdk, nets, cache):
        self.nets = nets
        self.batch = SDKBatch(sdk, len(ROUTES) * COPIES, 2, cache)

    def select(self, qpos, qvel):
        start = perf_counter()
        batch = self.batch
        starts = list(planning_starts(qpos, batch.sdk.q, batch.sdk.limits))
        for h in range(len(ROUTES)):
            for i, q in enumerate(starts):
                batch.reset_one(h * COPIES + i, q, qvel, np.zeros(24))
        obs = batch.step()
        stable, xy = [], []
        runs = np.zeros(len(obs), dtype=int)
        switch_tick = np.full(len(obs), -1)
        initial, following = np.repeat(np.array(ROUTES), COPIES, axis=0).T
        for tick in range(HORIZON):
            runs = (runs + 1) * support_transfer(obs[:, 80:85])
            switch_tick[(initial != following) & (switch_tick < 0) & (runs >= 5)] = tick
            owner = np.where(switch_tick < 0, initial, following)
            delta = np.empty((len(obs), 24), dtype=np.float32)
            for i, net in enumerate(self.nets):
                mask = owner == i
                delta[mask] = net.actor(torch.from_numpy(obs[mask, :80])).numpy()
            obs = batch.step(sdk_action(batch.sdk, delta))
            if tick >= HORIZON - WINDOW:
                stable.append(
                    ((obs[:, 78] > 0.65) & (obs[:, 74] > 0.85) & (obs[:, 85] > 0.5)).reshape(len(ROUTES), COPIES)
                )
                xy.append(np.array([d.qpos[:2] for d in batch.data]).reshape(len(ROUTES), COPIES, 2))
        ranking, counts, drift = ranks(np.array(stable), np.array(xy))
        selected = max(range(len(ROUTES)), key=ranking.__getitem__)
        return dict(
            chosen=selected,
            ranking=ranking,
            planning_switch_ticks=switch_tick.reshape(len(ROUTES), COPIES).tolist(),
            upright_ticks=counts,
            drift_m=drift,
            planning_pose_sha256=[sha256(q.tobytes()).hexdigest() for q in starts],
            scored_pose_sha256=sha256(qpos.tobytes()).hexdigest(),
            elapsed_s=perf_counter() - start,
        )


class PreviewCommand(StandCommand):
    def __init__(self, preview, boundary, original):
        super().__init__(None, boundary, original)
        self.preview = preview
        self.decision = None
        self.support_run = 0
        self.transfer_tick = None

    def at(self, obs, ref, t, data, sdk):
        if self.decision is None:
            if t != 0:
                raise ValueError("Choose once, before applying the first command")
            self.decision = self.preview.select(data.qpos.copy(), data.qvel.copy())
        before, after = ROUTES[self.decision["chosen"]]
        if before != after and self.transfer_tick is None:
            self.support_run = self.support_run + 1 if support_transfer(measurements(sdk, data)[:5]) else 0
            if self.support_run >= 5:
                self.transfer_tick = t
        self.net = self.preview.nets[before if self.transfer_tick is None else after]
        return super().at(obs, ref, t, data, sdk)


def load_teacher(folder):
    sel = read(folder / "selection.json")
    p = folder / f"update-{sel['update']}.pt"
    if (
        digest(p) != sel["sha256"]
        or read(folder / "complete.json")["checkpoints"][str(sel["update"])] != sel["sha256"]
    ):
        raise ValueError("Selected weight hash mismatch")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    teacher = Getup(ck["model"]["actor.0.weight"].shape[1]).eval()
    if ck["updates"] != sel["update"]:
        raise ValueError("Unexpected checkpoint update")
    teacher.load_state_dict(ck["model"])
    return teacher


@torch.inference_mode()
def run(teachers, roll_panel, knee_panel, work):
    torch.set_num_threads(1)
    cfg = settings()
    sdk = robot(cfg)
    other, recent = [read(p / "score.json") for p in teachers]
    data = read(teachers[1] / "dataset.json")
    if digest(roll_panel) != data["roll_panel"] or digest(knee_panel) != data["knee_panel"]:
        raise ValueError("Changed motion panel")
    rows = read(roll_panel)["motions"] + [r for r in read(knee_panel)["motions"] if r["key"] in data["knee_keys"]]
    if len(rows) != 14 or len({r["key"] for r in rows}) != 14 or any(r["split"] != "train" for r in rows):
        raise ValueError("Expected training-only panel")
    refs = load_floor_references(cfg, rows)
    preview = Preview(sdk, [load_teacher(p) for p in teachers], work / "native")
    results = []
    for r in rows:
        k = r["key"]
        roll = k in recent["results"]
        panels = [p["results"][k]["cases"] if roll else p["knee"][k] for p in (other, recent)]
        for controls in zip(*panels, strict=True):
            b = controls[0]
            end = b["hold"]["source_ticks"]
            if not all(
                x["reset"] == b["reset"] and x["seed"] == b["seed"] and x["hold"]["source_ticks"] == end
                for x in controls
            ):
                raise ValueError("Unpaired controls")
            actor = PreviewCommand(preview, end, len(refs[k]["future"]))
            c = evaluate(sdk, cfg, None, refs[k], b["seed"], end, controller=actor)
            d = actor.decision
            before = ROUTES[d["chosen"]][0]
            d["scored_switch_tick"] = actor.transfer_tick
            if c["reset"] != b["reset"]:
                raise ValueError("Scored start differs from fixed controls")
            for i, net in enumerate(preview.nets):
                if before == i and actor.transfer_tick is None:
                    replay = c
                else:
                    replay = evaluate(sdk, cfg, net, refs[k], b["seed"], end)
                if any(
                    replay[f] != controls[i][f]
                    for f in (
                        "seed",
                        "reset",
                        "hold",
                        "original_hold",
                        "task_hold",
                        "native_hold",
                        "physical",
                        "first_failure",
                        "survival_s",
                    )
                ):
                    raise ValueError(f"Teacher {i} does not reproduce {k} seed {b['seed']}")
            if len(set([d["scored_pose_sha256"], *d["planning_pose_sha256"]])) != COPIES + 1:
                raise ValueError("Duplicate planning or scored state")
            results.append(
                dict(
                    key=k,
                    person=r["subject"],
                    group="roll" if roll else "knee",
                    preview=d,
                    measured=c,
                    previous_holds=[x["task_hold"] for x in controls],
                )
            )
        write(work / "cases.json", results)
    rolls = [r for r in results if r["group"] == "roll"]
    knees = [r for r in results if r["group"] == "knee"]
    robust_people = sorted(
        {r["person"] for r in rolls if all(x["measured"]["task_hold"] for x in rolls if x["key"] == r["key"])}
    )
    lost = [
        [r["key"], r["measured"]["seed"]]
        for r in rolls
        if any(r["previous_holds"]) and not r["measured"]["task_hold"]
    ]
    if (len(rolls), len(knees)) != (16, 12):
        raise ValueError("Incomplete physical score")
    kept = sum(r["measured"]["strict_hold"] for r in knees)
    metrics = dict(
        roll_loaded=sum(r["measured"]["task_hold"] for r in rolls),
        roll_boundary=sum(r["measured"]["hold"]["source_recovered"] for r in rolls),
        roll_native=sum(r["measured"]["native_hold"] for r in rolls),
        reserved_loaded=sum(r["person"] == data["reserved"] and r["measured"]["task_hold"] for r in rolls),
        knee_strict=kept,
        previous_lost=len(lost),
        planning_steps=len(results) * COPIES * len(ROUTES) * HORIZON,
        scored_switches=sum(r["preview"]["scored_switch_tick"] is not None for r in results),
    )
    write(
        work / "audit.json",
        dict(
            metrics=metrics,
            lost=lost,
            robust_people=robust_people,
            cases=digest(work / "cases.json"),
            eligible=kept == 12 and not lost and len(robust_people) >= 2 and data["reserved"] in robust_people,
            delay_ms=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teachers", nargs=2, type=Path, required=True)
    for k in ("roll-panel", "knee-panel", "work"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
