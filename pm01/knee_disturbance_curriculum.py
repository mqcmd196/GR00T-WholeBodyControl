"""Adapt the knee command after a measured roll handoff using physically disturbed knee starts."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import rot, settings, simulate
from pm01.floor_pose_transfer import align_reference
from pm01.floor_stand_handoff import HOLD_TICKS, StandHandoff, final_pose_hold, hold_metrics
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.roll_righting_feedback import split_recordings, write_frozen
from pm01.roll_support_search import DEPTH, TICKS, MotorPath, joint_endpoint, motor_action, segment, support
from pm01.roll_to_knee import ACTIVE, CHECK, PREP, KneeProbe, run_case

# The final four generations always train on true roll starts with the unchanged motor preparation.
STAGES = (15, 15, 45, 45, "roll", "roll", "roll", "roll")
PAIRS = 6
SHAPE = (len(ACTIVE), 8)


def desired_offsets(weights, up_error, height_error, omega, velocity_z, loads, lateral_load):
    even = np.array([up_error[0], height_error / 0.3, omega[1] / 3, velocity_z, loads["trunk"]])
    odd = np.array([up_error[1], omega[0] / 3, lateral_load])
    symmetric = weights[:, :5] @ even.clip(-1, 1)
    lateral = weights[:, 5:] @ odd.clip(-1, 1)
    return 0.6 * np.tanh(np.stack((symmetric + lateral, symmetric - lateral), axis=1))


class KneeFeedback:
    def __init__(self, sdk, weights):
        self.w = weights
        self.cols = np.array(sdk.cols).reshape(-1, 2)
        self.signs = np.ones_like(self.cols, dtype=float)
        self.signs[:, 1] = sdk.mirror[self.cols[:, 0], self.cols[:, 1]]
        if not np.all(np.abs(self.signs) == 1):
            raise ValueError("Unmapped knee feedback joint")
        self.delta = np.zeros_like(self.signs)
        self.applied = 0
        self.peak = 0.0
        self.enabled = None
        self.samples = []

    def action(self, raw, sdk, data, tick, goal):
        n = len(goal["future"])
        if tick >= n:
            return raw
        z = float(data.xpos[sdk.base, 2])
        up = data.xmat[sdk.base, 6:9]
        up_error = rot(goal["root_quat_w"][tick]).as_matrix()[2] - up
        height_error = goal["root_pos_w"][tick, 2] - z
        if self.enabled is None:
            # Keep the unmodified controller near its demonstrated initial knee posture.
            self.enabled = bool(abs(height_error) > 0.06 or np.linalg.norm(up_error) > 0.30)
        loads = support(sdk, data)
        self.samples.append(
            [
                z,
                float(up[2]),
                float(np.linalg.norm(data.qvel[:3])),
                *[loads[k] for k in ("arm", "foot", "knee", "trunk")],
            ]
        )
        if not self.enabled:
            return raw
        leg_load = sdk.contact_state.fractions(sdk.m, data)
        desired = (
            desired_offsets(
                self.w, up_error, height_error, data.qvel[3:6], data.qvel[2], loads, leg_load[2] - leg_load[3]
            )
            * self.signs
        )
        self.delta += np.clip(desired - self.delta, -0.08, 0.08)
        correction = self.delta * np.clip((n - 1 - tick) / 10, 0, 1)
        pos = sdk.offset + sdk.scale * raw.flatten().numpy().clip(-20, 20)
        q = pos[self.cols]
        shift = (
            np.clip(
                q + correction, np.minimum(q, sdk.limits[0, self.cols]), np.maximum(q, sdk.limits[1, self.cols])
            )
            - q
        )
        if not np.any(shift):
            return raw
        cmd = raw.clone()
        cmd.reshape(-1)[self.cols] = torch.as_tensor(
            ((q + shift - sdk.offset[self.cols]) / sdk.scale[self.cols]).clip(-20, 20), dtype=raw.dtype
        )
        applied = (cmd.flatten().numpy().clip(-20, 20) - raw.flatten().numpy().clip(-20, 20)) * sdk.scale
        self.applied += int(np.any(applied))
        self.peak = max(self.peak, float(np.max(np.abs(applied))))
        return cmd

    def receipt(self):
        a = np.asarray(self.samples)
        names = ("height_m", "up", "base_speed", "arm", "foot", "knee", "trunk")
        # A dense training signal at the end of the knee command. The standing gate still uses 100 physical ticks.
        quality = (
            np.clip(a[:, 0] / 0.65, 0, 1)
            * np.clip((a[:, 1] + 1) / 2, 0, 1)
            * (0.25 + 0.75 * np.clip(a[:, 4], 0, 1))
        )
        return dict(
            enabled=self.enabled,
            applied_ticks=self.applied,
            peak_rad=self.peak,
            observed_ticks=len(a),
            entry=dict(zip(names, a[0], strict=True)),
            terminal=dict(zip(names, a[-25:].mean(0), strict=True)),
            terminal_quality=float(quality[-25:].mean()),
        )


def disturbed_targets(sdk, initial_q, goal_q, offsets, reflected, length):
    """Drive the last segments from the actual knee pose without moving the base or replacing state."""
    if length not in (0, TICKS, 3 * TICKS):
        raise ValueError("Unexpected physical disturbance duration")
    if not length:
        return []
    points = [joint_endpoint(sdk, goal_q, r, reflected) for r in offsets[-(length // TICKS) :]]
    return np.concatenate([segment(a, b) for a, b in zip([initial_q, *points[:-1]], points, strict=True)])


def knee_start(sdk, cfg, actor, goal, offsets, reflected, length, weights, seed):
    n = len(goal["future"])
    physical_ref = final_pose_hold(goal)
    while len(physical_ref["future"]) < length + n + HOLD_TICKS:
        physical_ref = final_pose_hold(physical_ref)
    sdk.seed = seed
    sdk.reset_ref = goal
    sdk.command = final_pose_hold(goal)
    sdk.clock = np.clip(np.arange(length + n + HOLD_TICKS) - length, 0, len(sdk.command["future"]) - 1)
    feedback = KneeFeedback(sdk, weights)

    class DisturbedKnee(StandHandoff):
        def at(self, obs, ref, t, data, sdk):
            if t == 0:
                self.targets = disturbed_targets(
                    sdk, data.qpos[sdk.q].copy(), goal["dof_pos"][0], offsets, reflected, length
                )
            if t < length:
                return torch.from_numpy(motor_action(sdk, self.targets[t])).reshape(1, -1)
            return feedback.action(super().at(obs, ref, t, data, sdk), sdk, data, t - length, goal)

    control = DisturbedKnee(actor, None, length + n)
    out = simulate(sdk, cfg, control, physical_ref, 0, steps=length + n + HOLD_TICKS, observe_after_failure=True)
    hold = hold_metrics(sdk, control, True)
    return dict(
        hold=hold,
        task_hold=hold["strict_hold"],
        feedback=feedback.receipt(),
        survival_s=out["survival_s"],
        first_failure=out["first_failure"],
    )


def full_roll(sdk, cfg, actor, native, goal, offsets, weights, seed):
    feedback = KneeFeedback(sdk, weights)

    class StabilizedRoll(MotorPath):
        def at(self, obs, ref, t, data, sdk):
            raw = super().at(obs, ref, t, data, sdk)
            return feedback.action(raw, sdk, data, t - PREP, goal) if t >= PREP else raw

    case = run_case(sdk, cfg, actor, native, goal, offsets, "search", seed, controller=StabilizedRoll)
    return case, feedback.receipt()


def fitness(cases):
    return (
        sum(c["task_hold"] for c in cases),
        sum(c["hold"]["source_recovered"] for c in cases),
        sum(c["hold"]["upright_feet_only_ticks"] for c in cases),
        float(np.mean([c["feedback"]["terminal_quality"] for c in cases])),
    )


def result_gate(scores, positive):
    gains = []
    lost = []
    for k, r in scores.items():
        cs = r["cases"]
        if len(cs) != 2 or {c["seed"] for c in cs} != set(CHECK):
            raise ValueError("Expected both paired scoring starts")
        if all(c["candidate"]["task_hold"] for c in cs) and all(
            not all(c["control_holds"][m] for c in cs) for m in ("direct", "straight", "learned", "search")
        ):
            gains.append(k)
        lost.extend(
            [k, c["seed"]] for c in cs if any(c["control_holds"].values()) and not c["candidate"]["task_hold"]
        )
    people = sorted({scores[k]["subject"] for k in gains})
    kept = sum(c["candidate"]["hold"]["strict_hold"] for cs in positive.values() for c in cs)
    return dict(
        gains=gains,
        people=people,
        lost=lost,
        knee_controls_kept=kept,
        eligible=len(people) >= 2 and "A416" in people and not lost and kept == 12,
    )


@torch.inference_mode()
def study(search, preparation, roll_panel, knee_panel, checkpoint, output):
    torch.set_num_threads(1)
    plan = read(search / "plan.json")
    selected = read(search / "selected.json")
    prior = read(preparation / "plan.json")
    search_audit = read(search / "audit.json")
    if (
        plan["parent"] != digest(preparation / "audit.json")
        or search_audit["selected"] != digest(search / "selected.json")
        or search_audit["plan"] != digest(search / "plan.json")
        or plan["checkpoint"] != digest(checkpoint)
        or prior["rolls"] != digest(roll_panel)
        or prior["knees"] != digest(knee_panel)
        or search_audit["eligible"]
    ):
        raise ValueError("Unexpected source rollout or checkpoint")
    rows = read(roll_panel)["motions"]
    fit, reserved = split_recordings(rows)
    knees = [r for r in read(knee_panel)["motions"] if r["key"] in prior["donors"] and r["split"] == "train"]
    if fit != plan["fit"] or reserved != "A416" or len(knees) != 6 or plan["delay_ms"] != 0:
        raise ValueError("Unexpected physical training split")
    cfg = settings()
    sdk = KneeProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    refs = load_floor_references(cfg, rows + knees)
    actor = load_actor(checkpoint)
    routes = {k: np.array(selected["bank"][j]) for k, j in plan["route"].items()}
    goals = {k: align_reference(refs[j], refs[k])[0] for k, j in prior["assigned"].items()}
    zero = np.zeros(SHAPE)
    write_frozen(
        output / "plan.json",
        dict(
            search=digest(search / "audit.json"),
            bank=digest(search / "selected.json"),
            checkpoint=digest(checkpoint),
            prep=digest(preparation / "audit.json"),
            fit=fit,
            reserved=reserved,
            stages=list(STAGES),
            pairs=PAIRS,
            checks=list(CHECK),
            delay_ms=0,
            split="train",
        ),
    )
    ph = digest(output / "plan.json")

    def evaluate(w, stage):
        cases = []
        for k in fit:
            if stage == "roll":
                c, fb = full_roll(sdk, cfg, actor, refs[k], goals[k], routes[k], w, 0)
                cases.append(dict(hold=c["hold"], task_hold=c["task_hold"], feedback=fb))
            else:
                reflected = rot(refs[k]["root_quat_w"][0]).as_matrix()[2, 1] < 0
                cases.append(knee_start(sdk, cfg, actor, goals[k], routes[k], reflected, stage, w, 0))
        return cases

    incumbent = zero
    for gen, stage in enumerate(STAGES, 1):
        path = output / f"generation-{gen:02d}.json"
        if not path.exists():
            noise = np.random.default_rng(7560400 + gen).normal(size=(PAIRS, *SHAPE)) * 0.45
            candidates = np.concatenate([incumbent[None], incumbent + noise, incumbent - noise]).clip(-2, 2)
            trials = []
            for w in candidates:
                cases = evaluate(w, stage)
                trials.append(dict(weights=w.tolist(), rank=fitness(cases), cases=cases))
            best = max(range(len(trials)), key=lambda i: trials[i]["rank"])
            write(path, dict(plan=ph, generation=gen, stage=stage, selected=best, trials=trials))
        entry = read(path)
        if (
            entry["plan"] != ph
            or entry["stage"] != stage
            or not np.array_equal(entry["trials"][0]["weights"], incumbent)
        ):
            raise ValueError("Stale curriculum generation")
        incumbent = np.array(entry["trials"][entry["selected"]]["weights"])
    write_frozen(output / "selected.json", dict(plan=ph, last=digest(path), weights=incumbent.tolist()))
    wh = digest(output / "selected.json")
    positive_path = output / "knee-controls.json"
    if not positive_path.exists():
        history = read(preparation / "knee-controls.json")["cases"]
        positive = {}
        for k, cases in history.items():
            positive[k] = []
            for h in cases:
                data = knee_start(sdk, cfg, actor, refs[k], np.zeros((DEPTH, 24)), False, 0, zero, h["seed"])
                if (
                    not data["task_hold"]
                    or any(data["hold"][n] != val for n, val in h["case"].items() if n in data["hold"])
                    or data["first_failure"] != h["case"]["first_failure"]
                    or data["survival_s"] != h["case"]["survival_s"]
                ):
                    raise ValueError("Positive knee control differs from archived trial")
                cand = knee_start(sdk, cfg, actor, refs[k], np.zeros((DEPTH, 24)), False, 0, incumbent, h["seed"])
                positive[k].append(dict(seed=h["seed"], original=data, candidate=cand))
        write(positive_path, dict(selected=wh, cases=positive))
    positive = read(positive_path)
    if positive["selected"] != wh:
        raise ValueError("Stale knee controls")
    scores = {}
    old = read(preparation / "partial.json")["results"]
    for r in rows:
        k = r["key"]
        path = output / k / "score.json"
        if not path.exists():
            cs = []
            for h, b in zip(read(search / k / "score.json")["cases"], old[k]["cases"], strict=True):
                c, fb = full_roll(sdk, cfg, actor, refs[k], goals[k], routes[k], zero, h["seed"])
                if c != h["search"] or h["seed"] != b["seed"]:
                    raise ValueError("Frozen roll preparation and knee controller failed to reproduce")
                cand, measured = full_roll(sdk, cfg, actor, refs[k], goals[k], routes[k], incumbent, h["seed"])
                if cand["handoff"] != c["handoff"] or cand["reset"] != c["reset"]:
                    raise ValueError("Post-handoff comparison changed the physical preparation")
                cs.append(
                    dict(
                        seed=h["seed"],
                        original_feedback=fb,
                        control_holds=dict(
                            search=c["task_hold"],
                            **{m: b[m]["task_hold"] for m in ("direct", "straight", "learned")},
                        ),
                        candidate=cand,
                        feedback=measured,
                    )
                )
            write(path, dict(selected=wh, subject=r["subject"], cases=cs))
        scores[k] = read(path)
        if scores[k]["selected"] != wh:
            raise ValueError("Stale scored result")
    gate = result_gate(scores, positive["cases"])
    write(
        output / "audit.json",
        dict(plan=ph, selected=wh, gate=gate, scored=16, independent_test_used=False, allocated_gpu_seconds=0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("search", "preparation", "roll-panel", "knee-panel", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    study(**vars(parser.parse_args()))
