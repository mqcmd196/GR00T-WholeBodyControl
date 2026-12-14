"""Measure a causal, delay-aware direct teacher on training floor starts in the serial SDK."""

import argparse
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import SDKWalk, settings
from pm01.floor_reference_phase import CommandProbe, choose_command, run_case
from pm01.floor_stand_handoff import HOLD_TICKS
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance


def advance_pending(sdk, data, shadow, pending, observe=None):
    """Predict the state at application using only targets already issued to the physical plant."""
    mujoco.mj_copyData(shadow, sdk.m, data)
    fifo = deque(pending)
    dummy = np.zeros(24)
    for k in range(len(pending)):
        if observe:
            observe(k, shadow)
        # Each dummy is at the back of the FIFO. Only an original target reaches the plant.
        advance(sdk, shadow, dummy, fifo)


class QueueProbe(CommandProbe):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.shadow = mujoco.MjData(self.m)
        self.mode = "ordinary"
        self.delay = 0

    def init(self, ref):
        data = super().init(ref)
        self.pending = deque(data.qpos[self.q].copy() for _ in range(self.delay))
        self.expected = {}
        self.checks = 0
        self.predictions = 0
        self.max_error = 0.0
        self.max_pelvis_change = 0.0
        return data

    def observations(self, data, ref, t, previous, hist):
        if self.mode == "ordinary" or self.delay == 0:
            return super().observations(data, ref, t, previous, hist)
        application = min(t + self.delay, len(self.clock) - 1)
        if self.mode == "lead":
            return SDKWalk.observations(self, data, self.command, self.clock[application], previous, hist)
        if self.mode != "predict":
            raise ValueError("Unknown delay treatment")
        if t:
            self.pending.popleft()
            self.pending.append(self.offset + self.scale * previous)
        if t in self.expected:
            err = np.max(np.abs(np.r_[data.qpos, data.qvel] - self.expected.pop(t)))
            if not np.isfinite(err) or err > 1e-7:
                raise ValueError(f"Queued drive prediction did not reproduce measured dynamics at {t}: {err}")
            self.max_error = max(self.max_error, float(err))
            self.checks += 1

        def startup(k, state):
            # Fill the initial history with the actual resting observation and the known in-flight interval.
            action = previous if k == 0 else (self.pending[k - 1] - self.offset) / self.scale
            SDKWalk.observations(self, state, self.command, self.clock[k], action, hist)

        advance_pending(self, data, self.shadow, self.pending, startup if t == 0 else None)
        self.predictions += 1
        self.expected[t + self.delay] = np.r_[self.shadow.qpos, self.shadow.qvel]
        self.max_pelvis_change = max(
            self.max_pelvis_change, abs(float(self.shadow.xpos[self.base, 2] - data.xpos[self.base, 2]))
        )
        last_action = previous if t else (self.pending[-1] - self.offset) / self.scale
        return SDKWalk.observations(self, self.shadow, self.command, self.clock[application], last_action, hist)

    def receipt(self):
        return dict(
            predictions=self.predictions,
            checked_states=self.checks,
            max_error=self.max_error,
            max_pelvis_change_m=self.max_pelvis_change,
        )


def compare_applications(results, method, controls):
    gained_people, gained_sources = set(), set()
    gained, lost = [], []
    for key, r in results.items():
        delayed = [c for c in r["checks"] if c["delay_ms"] == 40]
        if len(delayed) != 2 or {c["seed"] for c in delayed} != {5553311, 5553312}:
            raise ValueError("Expected the two paired delayed training conditions")
        if all(c[method]["task_hold"] for c in delayed) and all(
            not all(c[ctrl]["task_hold"] for c in delayed) for ctrl in controls
        ):
            gained.append(key)
            gained_people.add(r["subject"])
            gained_sources.add(r["source"])
        for c in delayed:
            if not c[method]["task_hold"] and any(c[ctrl]["task_hold"] for ctrl in controls):
                lost.append(dict(key=key, seed=c["seed"]))
    return dict(
        gained=gained,
        people=sorted(gained_people),
        recordings=sorted(gained_sources),
        lost=lost,
        eligible=len(gained_people) >= 2 and len(gained_sources) >= 2 and not lost,
    )


@torch.inference_mode()
def run(work, training, search, review, output):
    torch.set_num_threads(1)
    # The validation receipt establishes the prior disposition. Only training references enter these rollouts.
    disposition = read(review / "verified.json")
    va = read(review / "audit.json")
    if (
        va["split"] != "validation"
        or va["independent_test_used"]
        or va["outcome"]["eligible_for_command_distillation"]
        or disposition["outcome"] != va["outcome"]
        or disposition["files"]["audit.json"] != digest(review / "audit.json")
    ):
        raise ValueError("Expected the prior failed command validation")
    train_plan = read(training / "plan.json")
    old = read(training / "partial.json")
    ta = read(training / "audit.json")
    ck = work / "teacher/update-2400.pt"
    if (
        ta["split"] != "train"
        or ta["independent_test_used"]
        or ta["plan"] != digest(training / "plan.json")
        or ta["partial"] != digest(training / "partial.json")
        or not ta["gates"]["task_hold"]["linear"]["eligible"]
        or train_plan["inputs"]["teacher"] != digest(ck)
        or train_plan["inputs"]["bank"] != digest(work / "achieved-panel.json")
        or train_plan["inputs"]["prior"] != digest(search / "audit.json")
        or read(search / "audit.json")["selection"] != digest(search / "selection.json")
    ):
        raise ValueError("Training bank, teacher or physical controls changed")
    parents = {r["key"]: r for r in read(work / "lying-training-panel.json")["motions"]}
    bank = read(work / "achieved-panel.json")["motions"]
    rows = {r["key"]: r for r in read(search / "selection.json")["rows"]}
    for b in bank:
        r = parents[b["parent_key"]]
        if r["subject"] != b["subject"] or r["source"] != b["source"]:
            raise ValueError("Native and achieved recording lineage differs")
        rows.setdefault(r["key"], r)
    donors = train_plan["qualified_donors"]
    source_bank = [r for r in bank if r["key"] in donors]
    if any(r["split"] != "train" for r in [*rows.values(), *source_bank]) or len(
        {r["source"] for r in rows.values()}
    ) != len(rows):
        raise ValueError("Expected distinct native training sources")
    inputs = dict(
        teacher=digest(ck),
        bank=digest(work / "achieved-panel.json"),
        training=digest(training / "audit.json"),
        disposition=digest(review / "verified.json"),
        source=digest(work / "lying-training-panel.json"),
    )
    protocol = dict(
        inputs=inputs,
        split="train",
        targets=list(rows),
        donors=donors,
        seeds=train_plan["seeds"],
        delays=train_plan["delays"],
        independent_test_used=False,
    )
    plan = output / "plan.json"
    if plan.exists() and read(plan) != protocol:
        raise ValueError("Frozen queue experiment inputs changed")
    write(plan, protocol)
    cfg = settings()
    sdk = QueueProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    refs = load_floor_references(cfg, list(rows.values()) + source_bank)
    actor = load_actor(ck, student=False)
    results = {}
    for key, row in rows.items():
        dest = output / key / "case.json"
        if dest.exists():
            item = read(dest)
            if item["plan"] != digest(plan):
                raise ValueError("Stale per-recording evidence")
        else:
            native = refs[key]
            n = len(native["future"])
            selected, cmd, clock, _, scores = choose_command(row, refs, donors, sdk, cfg)
            prior = old["results"].get(key)
            if prior and (selected != prior["donor"] or clock.tolist() != prior["linear_clock"]):
                raise ValueError("Training donor choice changed")
            checks = []
            for seed in protocol["seeds"]:
                for ms in protocol["delays"]:
                    sdk.delay = ms // 20
                    sample = dict(seed=seed, delay_ms=ms)
                    start = None
                    for name, mode in (
                        ("baseline", "ordinary"),
                        ("linear", "ordinary"),
                        ("lead", "lead"),
                        ("predict", "predict"),
                    ):
                        sdk.mode = mode
                        ref, mapping = (native, np.arange(n)) if name == "baseline" else (cmd, clock)
                        case = run_case(sdk, cfg, actor, native, ref, mapping, seed, ms)
                        if start is None:
                            start = sdk.actual_initial.copy()
                        else:
                            np.testing.assert_array_equal(sdk.actual_initial, start)
                        if prior and name in ("baseline", "linear"):
                            paired = next(c for c in prior["checks"] if c["seed"] == seed and c["delay_ms"] == ms)
                            if case != paired[name]:
                                raise ValueError("Historical training replay changed")
                        sample[name] = case
                    sample["prediction"] = sdk.receipt()
                    if ms == 0:
                        if (
                            not sample["linear"] == sample["lead"] == sample["predict"]
                            or sample["prediction"]["predictions"] != 0
                        ):
                            raise ValueError("Zero-delay physical control changed")
                    elif sdk.predictions != n + HOLD_TICKS or sdk.checks != sdk.predictions - sdk.delay:
                        raise ValueError("Missing actuation-state readbacks")
                    checks.append(sample)
            item = dict(
                plan=digest(plan),
                key=key,
                subject=row["subject"],
                source=row["source"],
                support=row["target_support"],
                donor=selected,
                clock=clock.tolist(),
                scores=scores,
                checks=checks,
            )
            write(dest, item)
        results[key] = item
        write(output / "partial.json", dict(plan=digest(plan), results=results))
    gates = {
        m: compare_applications(results, m, ctrl)
        for m, ctrl in (("lead", ["baseline", "linear"]), ("predict", ["baseline", "linear", "lead"]))
    }
    choice = next((m for m in ("predict", "lead") if gates[m]["eligible"]), None)
    write(
        output / "audit.json",
        dict(
            plan=digest(plan),
            partial=digest(output / "partial.json"),
            split="train",
            endpoint="40ms_functional_hold",
            gates=gates,
            selected=choice,
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "training", "search", "review", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    run(**vars(p.parse_args()))
