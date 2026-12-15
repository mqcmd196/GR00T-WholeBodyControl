"""Reassess fixed get-up teachers from the measured SDK state during recovery."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

from pm01.eval_sdk_getup import StandCommand, evaluate
from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.sdk_getup_batch import SDKBatch
from pm01.sdk_getup_policy import policy_state, sdk_action
from pm01.sdk_getup_preview import COPIES, HORIZON, WINDOW, load_teacher, planning_starts

REPLAN_TICKS = 50
SUPPORT_TICKS = 25


def select_backup(incumbent, standing_ticks, drift):
    if (
        standing_ticks.shape != (3, COPIES)
        or drift.shape != standing_ticks.shape
        or not np.isfinite(drift).all()
        or (drift < 0).any()
        or (standing_ticks < 0).any()
        or (standing_ticks > WINDOW + SUPPORT_TICKS).any()
    ):
        raise ValueError("Incomplete get-up forecasts")
    counts = ((standing_ticks == WINDOW + SUPPORT_TICKS) & (drift <= 0.20)).sum(axis=1)
    best = int(np.argmax(counts))
    return (best if counts[best] > counts[incumbent] else incumbent), counts.tolist()


class FeedbackPlanner:
    def __init__(self, sdk, nets, cache):
        if [n.actor[0].in_features for n in nets] != [85, 80, 80]:
            raise ValueError("Expected the bilateral teacher followed by two proprioceptive teachers")
        self.nets = nets
        self.batch = SDKBatch(sdk, len(nets) * COPIES, 2, cache, include_contacts=True)
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.integration = np.empty(mujoco.mj_stateSize(sdk.m, self.state_spec))

    @torch.inference_mode()
    def select(self, data, previous, incumbent):
        start = perf_counter()
        batch = self.batch
        sdk = batch.sdk
        poses = list(planning_starts(data.qpos, sdk.q, sdk.limits))
        mujoco.mj_getState(sdk.m, data, self.integration, self.state_spec)
        # Restore time, velocities, warm start and applied forces before perturbing the joints.
        for i, branch in enumerate(batch.data):
            mujoco.mj_setState(sdk.m, branch, self.integration, self.state_spec)
            branch.qpos[:] = poses[i % COPIES]
            batch.previous[i] = previous
            mujoco.mj_forward(sdk.m, branch)
        obs = batch.step()
        n = len(batch.data)
        commands = np.empty((n, 24), np.float64)
        stable = np.zeros(n, int)
        drift = np.zeros(n)
        for t in range(HORIZON):
            for i, net in enumerate(self.nets):
                group = slice(i * COPIES, (i + 1) * COPIES)
                state = torch.from_numpy(obs[group])
                x = policy_state(state) if net.actor[0].in_features == 85 else state[:, :80]
                commands[group] = sdk_action(sdk, net.actor(x).numpy())
            if t == HORIZON - WINDOW:
                origin = np.stack([b.qpos[:2] for b in batch.data])
            obs = batch.step(commands)
            if t >= HORIZON - WINDOW - SUPPORT_TICKS:
                stable += (obs[:, 78] > 0.65) & (obs[:, 74] > 0.85) & (obs[:, 85] > 0.5)
            if t >= HORIZON - WINDOW:
                xy = np.stack([b.qpos[:2] for b in batch.data])
                drift = np.maximum(drift, np.linalg.norm(xy - origin, axis=1))
        stable = stable.reshape(len(self.nets), COPIES)
        drift = drift.reshape(len(self.nets), COPIES)
        selected, counts = select_backup(incumbent, stable, drift)
        return dict(
            incumbent=incumbent,
            selected=selected,
            passes=counts,
            stable_ticks=stable.tolist(),
            drift_m=drift.tolist(),
            actual_pose=sha256(data.qpos.tobytes()).hexdigest(),
            planning_poses=[sha256(q.tobytes()).hexdigest() for q in poses],
            prior_command=sha256(previous.tobytes()).hexdigest(),
            elapsed_s=perf_counter() - start,
        )


class FeedbackCommand(StandCommand):
    def __init__(self, planner, end, native_end):
        super().__init__(planner.nets[0], end, native_end)
        self.planner = planner
        self.owner = 0
        self.decisions = []

    def at(self, obs, ref, t, data, sdk):
        if t % REPLAN_TICKS == 0:
            decision = self.planner.select(data, self.previous, self.owner)
            self.owner = decision["selected"]
            self.net = self.planner.nets[self.owner]
            self.decisions.append(dict(tick=t, **decision))
        return super().at(obs, ref, t, data, sdk)


@torch.inference_mode()
def run(teachers, previous_preview, roll_panel, knee_panel, work):
    if (work / "cases.json").exists() or (work / "audit.json").exists():
        raise FileExistsError(f"SDK feedback results already exist in {work}")
    torch.set_num_threads(1)
    data = read(teachers[0] / "dataset.json")
    preview = read(previous_preview / "cases.json")
    old_audit = read(previous_preview / "audit.json")
    if old_audit["independent_test_used"] or old_audit["cases"] != digest(previous_preview / "cases.json"):
        raise ValueError("Changed previous preview results")
    if digest(roll_panel) != data["roll_panel"] or digest(knee_panel) != data["knee_panel"]:
        raise ValueError("Unexpected motion panel")
    rows = read(roll_panel)["motions"] + [r for r in read(knee_panel)["motions"] if r["key"] in data["knee_keys"]]
    if len(rows) != 14 or len({r["key"] for r in rows}) != 14 or any(r["split"] != "train" for r in rows):
        raise ValueError("Expected fourteen distinct training recordings")
    cfg = settings()
    sdk = robot(cfg)
    refs = load_floor_references(cfg, rows)
    nets = [load_teacher(p) for p in teachers]
    planner = FeedbackPlanner(sdk, nets, work / "native")
    scores = [read(p / "score.json") for p in teachers]
    old = {(r["key"], r["measured"]["seed"]): r["measured"] for r in preview}
    if len(old) != 28 or len(preview) != len(old):
        raise ValueError("Expected 28 unique previous SDK trials")
    for parent, score in zip(teachers, scores, strict=True):
        if score["independent_test_used"] or score["selection"] != digest(parent / "selection.json"):
            raise ValueError("Unverified fixed-teacher results")
    cases = []
    for row in rows:
        key = row["key"]
        ref = refs[key]
        roll = key in scores[0]["results"]
        panels = [s["results"][key]["cases"] if roll else s["knee"][key] for s in scores]
        for controls in zip(*panels, strict=True):
            seed = controls[0]["seed"]
            end = controls[0]["hold"]["source_ticks"]
            prior = old[key, seed]
            if any(
                (c["seed"], c["reset"], c["hold"]["source_ticks"]) != (seed, prior["reset"], end) for c in controls
            ):
                raise ValueError("Initial states or scoring clocks differ")
            for net, archived in zip(nets, controls, strict=True):
                replay = evaluate(sdk, cfg, net, ref, seed, end)
                if any(value != archived[k] for k, value in replay.items()):
                    raise ValueError(f"Fixed teacher does not reproduce {key}/{seed}")
            actor = FeedbackCommand(planner, end, len(ref["future"]))
            measured = evaluate(sdk, cfg, None, ref, seed, end, controller=actor)
            if measured["reset"] != prior["reset"]:
                raise ValueError("Changed physical start")
            metric = "task_hold" if roll else "strict_hold"
            cases.append(
                dict(
                    key=key,
                    person=row["subject"],
                    group="roll" if roll else "knee",
                    controls=[c[metric] for c in controls],
                    preview_control=prior[metric],
                    decisions=actor.decisions,
                    measured=measured,
                )
            )
            write(work / "cases.json", cases)
    rolls = [r for r in cases if r["group"] == "roll"]
    knees = [r for r in cases if r["group"] == "knee"]
    if (len(rolls), len(knees), len(old)) != (16, 12, 28):
        raise ValueError("Incomplete SDK comparison")
    people = sorted(
        {r["person"] for r in rolls if all(x["measured"]["task_hold"] for x in rolls if x["key"] == r["key"])}
    )
    losses = [
        [r["key"], r["measured"]["seed"]]
        for r in rolls
        if (any(r["controls"]) or r["preview_control"]) and not r["measured"]["task_hold"]
    ]
    kept = sum(r["measured"]["strict_hold"] for r in knees)
    metrics = dict(
        knee_strict=kept,
        roll_loaded=sum(r["measured"]["task_hold"] for r in rolls),
        roll_boundary=sum(r["measured"]["hold"]["source_recovered"] for r in rolls),
        roll_native=sum(r["measured"]["native_hold"] for r in rolls),
        reserved_loaded=sum(r["person"] == data["reserved"] and r["measured"]["task_hold"] for r in rolls),
        previous_lost=len(losses),
        switches=sum(q["incumbent"] != q["selected"] for r in cases for q in r["decisions"]),
        planning_frames=sum(len(r["decisions"]) for r in cases) * len(nets) * COPIES * HORIZON,
    )
    write(
        work / "audit.json",
        dict(
            cases=digest(work / "cases.json"),
            metrics=metrics,
            losses=losses,
            people=people,
            eligible=kept == 12 and not losses and len(people) >= 2 and data["reserved"] in people,
            delay_ms=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, nargs=3, required=True)
    for name in ("previous-preview", "roll-panel", "knee-panel", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
