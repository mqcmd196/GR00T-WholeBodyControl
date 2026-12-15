"""Recheck the frozen jump command and measure a separate two-second SONIC hold."""

from types import SimpleNamespace

import mujoco
import numpy as np

from pm01.evaluate import simulate
from pm01.floor_stand_handoff import HOLD_TICKS, final_pose_hold
from pm01.hop_replay import HopStart
from pm01.hop_teacher import evaluate_jump
from pm01.paths import CONFIG, WORK, digest, read, write

BANDS = tuple(f"{ms}-{gain}" for ms in (0, 20, 40) for gain in ("sdk", "nominal"))


class LoadedHopStart(HopStart):
    def init(self, ref):
        self.xy = []
        self.load = []
        self.weight = float(self.m.body_mass.sum() * abs(self.m.opt.gravity[2]))
        return super().init(ref)

    def errors(self, data, ref, t):
        errors = super().errors(data, ref, t)
        vertical = 0.0
        wrench = np.empty(6)
        for index, contact in enumerate(data.contact):
            if contact.dist > 0 or self.floor not in contact.geom:
                continue
            other = contact.geom2 if contact.geom1 == self.floor else contact.geom1
            if self.m.geom_bodyid[other] in self.feet:
                mujoco.mj_contactForce(self.m, data, index, wrench)
                vertical += max(0.0, wrench[0]) * abs(contact.frame[2])
        self.load.append(float(vertical / self.weight))
        self.xy.append(data.qpos[:2].copy())
        return errors


class Handoff:
    def __init__(self, command, actor, end):
        self.command = command
        self.actor = actor
        self.end = end

    def at(self, obs, ref, t, data, sdk):
        if t < self.end:
            return self.command.at(obs, ref, t, data, sdk)
        return self.actor(obs)


def hold_metrics(sdk, end, finished):
    ticks = len(sdk.load) - end
    if ticks <= 0:
        return dict(ticks=0, supported_ticks=0, passed=False)
    supported = [
        bool(floor) and floor.issubset(sdk.feet) and force >= 0.10 and z > 0.65 and upright > 0.85
        for floor, force, (z, upright) in zip(
            sdk.contacts[end:], sdk.load[end:], sdk.posture[end:], strict=True
        )
    ]
    drift = float(np.linalg.norm(np.asarray(sdk.xy[end:]) - sdk.xy[end - 1], axis=1).max())
    return dict(
        ticks=ticks, supported_ticks=int(sum(supported)), min_load_fraction=min(sdk.load[end:]),
        max_drift_m=drift, passed=bool(finished and ticks == HOLD_TICKS and all(supported) and drift <= 0.20),
    )


def jump_and_hold(sdk, cfg, command, actor, ref, delay):
    end = len(ref["future"])
    # Exactly one reset. The original reference, preview, motor queue and observation
    # history are preserved through the jump. Termination remains active in the tail.
    result = simulate(sdk, cfg, Handoff(command, actor, end), final_pose_hold(ref), delay)
    jump = evaluate_jump(
        sdk.heights[:end], sdk.contacts[:end], sdk.posture[:end], sdk.feet, expected_frames=end
    )
    # On failure the simulator stops immediately after measuring the offending frame.
    # A failure on the final command tick still belongs to the jump.
    completed = len(sdk.posture) > end
    hold = hold_metrics(sdk, end, result["completed"])
    return dict(
        **jump, completed=completed, survival_s=min(len(sdk.posture), end) * 0.02,
        first_failure=None if completed else result["first_failure"],
        hold=hold, hold_failure=result["first_failure"] if completed else None,
        jump_and_hold=bool(completed and jump["success"] and hold["passed"]),
    )


def summarize(cases, baseline):
    seeds = baseline["seeds"]
    if len(seeds) != 16 or len(set(seeds)) != 16:
        raise ValueError("Expected the 16 distinct validation starts")
    expected = {(band, seed) for band in BANDS for seed in seeds}
    rows = {(f"{c['delay_ms']}-{c['damping']}", c["seed"]): c for c in cases}
    if set(rows) != expected or len(rows) != len(cases):
        raise ValueError("Duplicate or missing jump trial")
    by_band = {}
    mismatches = []
    for band in BANDS:
        group = [rows[band, seed] for seed in seeds]
        actual = [r["completed"] and r["success"] for r in group]
        previous = baseline["prior_control"][band]
        frozen = baseline["integrated"][band]
        if any(len(bits) != len(seeds) or set(bits) - set("01") for bits in (previous, frozen)):
            raise ValueError("Invalid jump regression record")
        mismatches.extend(
            dict(band=band, seed=seed, expected=bit == "1", observed=value)
            for seed, bit, value in zip(seeds, frozen, actual, strict=True) if value != (bit == "1")
        )
        by_band[band] = dict(
            starts=len(group), recorded_control=previous.count("1"), jump=sum(actual),
            gained=sum(v and b == "0" for v, b in zip(actual, previous, strict=True)),
            lost=sum(not v and b == "1" for v, b in zip(actual, previous, strict=True)),
            completed_flight=sum(r["clearance_m"] >= 0.035 and r["consecutive_flight_ticks"] >= 3 for r in group),
            foot_landing=sum(r["clearance_m"] >= 0.035 and r["consecutive_flight_ticks"] >= 3
                             and r["landed"] for r in group),
            jump_and_hold=sum(r["jump_and_hold"] for r in group),
        )
    return dict(
        bands=by_band, totals={k: sum(b[k] for b in by_band.values()) for k in by_band[BANDS[0]]},
        matches_recorded_jumps=not mismatches, mismatches=mismatches,
    )


def check(output):
    from pm01.hop_command import replay

    baseline = CONFIG / "sim-jump-validation.json"
    protocol = read(baseline)
    output.mkdir(parents=True, exist_ok=False)
    model = WORK / "references/contact-hop"
    trials = output / "trials.json"
    replay(SimpleNamespace(
        policy=WORK / "controller/last.pt", model=model, sources=model / "sources.json",
        action_policy=sorted(model.glob("action-*.npz")), balance=None,
        seeds=protocol["seeds"], out=trials,
    ), measure_hold=True)
    result = summarize(read(trials)["cases"], protocol)
    result.update(
        manifest_sha256=digest(WORK / "manifest.json"), trials_sha256=digest(trials),
        validation_sha256=digest(baseline), new_validation=False, hold_ticks=HOLD_TICKS,
    )
    write(output / "summary.json", result)
    return result
