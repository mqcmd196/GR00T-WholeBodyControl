import os
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def jump(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01 import sim_jump
    return sim_jump


def samples(ticks):
    return SimpleNamespace(
        feet={3, 4}, contacts=[{3, 4} for _ in range(ticks)],
        posture=[(0.73, 1.0)] * ticks, load=[0.9] * ticks,
        xy=[np.zeros(2) for _ in range(ticks)], heights=[0.0] * ticks,
    )


@pytest.mark.parametrize("problem", ["contact", "no feet", "force", "drift", "height", "lean", "termination"])
def test_hold_requires_every_sample_and_continuous_foot_support(jump, problem):
    sdk = samples(265)
    assert jump.hold_metrics(sdk, 165, True)["passed"]
    if problem == "contact":
        sdk.contacts[200] = {3, 8}
    elif problem == "no feet":
        sdk.contacts[200] = set()
    elif problem == "force":
        sdk.load[165] = 0.099
    elif problem == "drift":
        sdk.xy[164][0] = 0.201
    elif problem == "height":
        sdk.posture[-1] = (0.65, 1.0)
    elif problem == "lean":
        sdk.posture[-1] = (0.75, 0.85)
    assert not jump.hold_metrics(sdk, 165, problem != "termination")["passed"]
    assert not jump.hold_metrics(samples(264), 165, True)["passed"]


@pytest.mark.parametrize("ticks", [165, 166, 264, 265])
def test_termination_on_or_after_jump_boundary_is_attributed_once(jump, monkeypatch, ticks):
    sdk = samples(ticks)
    for tick in range(20, 28):
        sdk.contacts[tick] = set()
        sdk.heights[tick] = 0.08
    failure = None if ticks == 265 else {"reasons": ["foot_pos_xyz"]}
    calls = []

    def simulate(robot, cfg, control, ref, delay):
        calls.append(delay)
        assert robot is sdk and len(ref["future"]) == 265
        assert control.at("q", ref, 164, None, sdk) == "command"
        assert control.at("q", ref, 165, None, sdk) == "ordinary"
        return dict(completed=failure is None, first_failure=failure)

    monkeypatch.setattr(jump, "simulate", simulate)
    ref = dict(future=np.arange(165)[:, None], dof_pos=np.zeros((165, 24)))
    command = SimpleNamespace(at=lambda *args: "command")
    result = jump.jump_and_hold(sdk, None, command, lambda obs: "ordinary", ref, 2)
    assert calls == [2]
    assert result["success"] and result["completed"] == (ticks > 165)
    assert result["first_failure"] == (failure if ticks <= 165 else None)
    assert result["hold_failure"] == (failure if ticks > 165 else None)
    assert result["hold"]["ticks"] == ticks - 165
    assert result["jump_and_hold"] == (ticks == 265)


def test_pairing_is_by_start_not_total_count(jump):
    from pm01.paths import CONFIG, read
    baseline = read(CONFIG / "sim-jump-validation.json")
    rows = []
    for band, results in baseline["integrated"].items():
        ms, damping = band.split("-")
        for seed, bit in zip(baseline["seeds"], results, strict=True):
            rows.append(dict(
                seed=seed, delay_ms=int(ms), damping=damping, completed=True,
                success=bit == "1", clearance_m=0.08, consecutive_flight_ticks=4,
                landed=True, jump_and_hold=False,
            ))
    result = jump.summarize(list(reversed(rows)), baseline)
    assert result["matches_recorded_jumps"]
    assert result["totals"]["recorded_control"] == 29
    assert result["totals"]["jump"] == 48 and not result["totals"]["jump_and_hold"]
    rows[0]["success"] = False
    next(r for r in rows[16:] if not r["success"])["success"] = True
    changed = jump.summarize(rows, baseline)
    assert changed["totals"]["jump"] == 48 and len(changed["mismatches"]) == 2
    assert not changed["matches_recorded_jumps"]
    with pytest.raises(ValueError, match="Duplicate or missing"):
        jump.summarize([*rows[:-1], rows[0]], baseline)
