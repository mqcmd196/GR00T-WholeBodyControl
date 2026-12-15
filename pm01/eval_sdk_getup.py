"""Score the reference-free get-up teacher in the serial SDK on both physical and original clocks."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_approach_command import loaded_hold
from pm01.floor_stand_handoff import HOLD_TICKS, StandHandoff, final_pose_hold, hold_metrics, strict_rise
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.roll_righting_feedback import write_frozen
from pm01.roll_to_knee import CHECK, PREP
from pm01.sdk_getup_batch import GROUPS, features, measurements
from pm01.sdk_getup_policy import Getup, sdk_action


def getup_observation(sdk, data, previous, width):
    x = features(sdk, data, previous)
    if width in (85, 88):
        x = np.r_[x, sdk.contact_state.fractions(sdk.m, data).clip(-2, 2)].astype(np.float32)
    if width in (83, 88):
        rotation = data.xmat[sdk.base].reshape(3, 3)
        x = np.r_[x, data.qvel[:2] @ rotation[:2]].astype(np.float32)
    return x


class StandCommand(StandHandoff):
    def __init__(self, net, end, native_end):
        super().__init__(None, None, end)
        self.net = net
        self.native = StandHandoff(None, None, native_end)
        self.previous = np.zeros(24)
        self.boundaries = {}

    def record_state(self, t, data, sdk):
        for ctrl in (self, self.native):
            if t == ctrl.end:
                ctrl.source_recovered = strict_rise(sdk)
                ctrl.hold_xy = data.qpos[:2].copy()
        if t in (0, PREP, self.native.end, self.end, self.end + HOLD_TICKS - 1):
            loads = measurements(sdk, data)
            self.boundaries[str(t)] = dict(
                height_m=float(data.xpos[sdk.base, 2]),
                up=float(data.xmat[sdk.base, 8]),
                speed_xy_m_s=float(loads[6]),
                load_body_weights=dict(zip(GROUPS, loads[:5].tolist(), strict=True)),
            )

    def at(self, obs, ref, t, data, sdk):
        self.record_state(t, data, sdk)
        x = getup_observation(sdk, data, self.previous, self.net.actor[0].in_features)
        action = sdk_action(sdk, self.net.actor(torch.from_numpy(x)).numpy())
        self.previous = action
        return torch.from_numpy(action)


def evaluate(s, cfg, net, ref, seed, boundary, *, controller=None):
    n = len(ref["future"])
    limit = max(boundary, n) + HOLD_TICKS
    extended = final_pose_hold(ref)
    while len(extended["future"]) < limit:
        extended = final_pose_hold(extended)
    s.seed = seed
    s.reset_ref = ref
    s.command = extended
    s.clock = np.arange(len(extended["future"]))
    actor = StandCommand(net, boundary, n) if controller is None else controller
    if (actor.end, actor.native.end) != (boundary, n):
        raise ValueError("Controller and scoring boundaries differ")
    out = simulate(s, cfg, actor, extended, 0, steps=limit, observe_after_failure=True)
    task = hold_metrics(s, actor, True)
    native = hold_metrics(s, actor.native, True)
    tracked = out["first_failure"] is None or out["survival_s"] > (n + HOLD_TICKS) * 0.02 + 1e-8
    return dict(
        seed=seed,
        reset=sha256(s.actual_initial.tobytes()).hexdigest(),
        task_hold=loaded_hold(task),
        native_hold=bool(tracked and loaded_hold(native)),
        strict_hold=task["strict_hold"],
        tracked=tracked,
        hold=task,
        original_hold=native,
        physical=actor.boundaries,
        first_failure=out["first_failure"],
        survival_s=out["survival_s"],
    )


def selection_rank(roll, knee):
    return (
        sum(c["task_hold"] for c in roll),
        sum(c["strict_hold"] for c in knee),
        sum(c["hold"]["source_recovered"] for c in roll),
        sum(c["hold"]["upright_feet_only_ticks"] for c in roll),
    )


@torch.inference_mode()
def review(work, roll_panel, knee_panel, preparation, curriculum, fit_only=False, paired_only=False):
    torch.set_num_threads(1)
    data = read(work / "dataset.json")
    finish = read(work / "complete.json")
    if data["roll_panel"] != digest(roll_panel) or data["knee_panel"] != digest(knee_panel):
        raise ValueError("Training sources and evaluation panel differ")
    prior = read(preparation / "plan.json")
    parent = read(curriculum / "audit.json")
    parent_spec = read(curriculum / "plan.json")
    if (
        parent_spec["prep"] != digest(preparation / "audit.json")
        or digest(curriculum / "plan.json") != parent["plan"]
        or parent["gate"]["eligible"]
    ):
        raise ValueError("Unexpected control group")
    roll_rows = read(roll_panel)["motions"]
    knees = [r for r in read(knee_panel)["motions"] if r["key"] in data["knee_keys"]]
    if (len(roll_rows), len(knees)) != (8, 6) or any(c["split"] != "train" for c in roll_rows + knees):
        raise ValueError("Unexpected panel")
    cfg = settings()
    s = robot(cfg)
    refs = load_floor_references(cfg, roll_rows + knees)
    fit = data["fit"]
    donors = prior["assigned"]
    net = Getup(read(work / "train-started.json").get("actor_inputs", 80)).eval()

    def load(i):
        path = work / f"update-{i}.pt"
        if digest(path) != finish["checkpoints"][str(i)]:
            raise ValueError("Checkpoint changed")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["updates"] != i or ck["dataset"] != data["dataset"]:
            raise ValueError("Checkpoint provenance mismatch")
        net.load_state_dict(ck["model"])

    def roll(k, seed):
        return evaluate(s, cfg, net, refs[k], seed, PREP + len(refs[donors[k]]["future"]))

    if paired_only:
        probes = read(work / "fit-probes.json")
        if read(work / "selection.json")["fit_probes"] != digest(work / "fit-probes.json") or [
            p["update"] for p in probes
        ] != sorted(map(int, finish["checkpoints"])):
            raise ValueError("Missing or changed checkpoint selection")
    else:
        probes = []
        for i in sorted(map(int, finish["checkpoints"])):
            load(i)
            r = [roll(k, 0) for k in fit]
            kn = [evaluate(s, cfg, net, refs[k], 0, len(refs[k]["future"])) for k in data["knee_keys"]]
            rank = selection_rank(r, kn)
            probes.append(dict(update=i, rank=list(rank), roll=r, knee=kn))
            write(work / "fit-probes.json", probes)
    i = max(probes, key=lambda p: p["rank"])["update"]
    locked = work / "selection.json"
    write_frozen(
        locked, dict(update=i, sha256=finish["checkpoints"][str(i)], fit_probes=digest(work / "fit-probes.json"))
    )
    if fit_only:
        return
    load(i)
    checks = {}
    gains = []
    lost = []
    for row in roll_rows:
        k = row["key"]
        ctrl = read(curriculum / k / "score.json")
        cs = []
        for b in ctrl["cases"]:
            c = roll(k, b["seed"])
            base = b["candidate"]
            if (
                c["reset"] != base["reset"]
                or c["hold"]["source_ticks"] != base["hold"]["source_ticks"]
                or c["original_hold"]["source_ticks"] != base["on_original_clock"]["source_ticks"]
            ):
                raise ValueError("Mismatched initial state or scoring boundary")
            c["controls"] = dict(**b["control_holds"], feedback=base["task_hold"])
            cs.append(c)
            if any(c["controls"].values()) and not c["task_hold"]:
                lost.append([k, b["seed"]])
        if len(cs) != 2 or {c["seed"] for c in cs} != set(CHECK):
            raise ValueError("Missing paired scoring starts")
        if all(c["task_hold"] for c in cs) and all(
            not all(c["controls"][m] for c in cs) for m in cs[0]["controls"]
        ):
            gains.append(k)
        checks[k] = dict(subject=row["subject"], cases=cs)
    knee = {
        k: [evaluate(s, cfg, net, refs[k], seed, len(refs[k]["future"])) for seed in (0, 267803)]
        for k in data["knee_keys"]
    }
    kept = sum(c["strict_hold"] for cs in knee.values() for c in cs)
    people = sorted({checks[k]["subject"] for k in gains})
    write(
        work / "score.json",
        dict(
            selection=digest(locked),
            results=checks,
            knee=knee,
            gains=gains,
            people=people,
            lost=lost,
            knee_kept=kept,
            eligible=len(people) >= 2 and data["reserved"] in people and kept == 12 and not lost,
            delay_ms=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "roll-panel", "knee-panel", "preparation", "curriculum"):
        p.add_argument("--" + key, type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true")
    mode.add_argument("--paired-only", action="store_true")
    review(**vars(p.parse_args()))
