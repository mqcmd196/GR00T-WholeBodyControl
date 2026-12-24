import copy
import os

import numpy as np
import pytest


@pytest.fixture
def handoff(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01 import stand_handoff_regression

    return stand_handoff_regression


def jump(seed, held):
    return dict(
        seed=seed,
        delay_ms=0,
        damping="sdk",
        completed=True,
        success=True,
        first_failure=None,
        frames=165,
        clearance_m=0.05,
        landed=True,
        consecutive_flight_ticks=5,
        hold=dict(passed=held),
        jump_and_hold=held,
        ordinary_ticks=100,
        handoff_obs_sha256=str(seed),
    )


def test_matches_by_condition_counts_gains_and_losses_separately(handoff):
    a, b = jump(1, True), jump(2, False)
    results = dict(ordinary=[a, b], replacement=[jump(2, True), jump(1, False)])
    reference = {handoff.key(r): r for r in (a, b)}
    report = handoff.compare(reference, results)
    assert report["total"]["jump"] == dict(before=2, after=2, gained=0, lost=0)
    assert report["total"]["jump_and_hold"] == dict(before=1, after=1, gained=1, lost=1)
    assert len(report["changed"]) == 2
    results["replacement"][0] = results["replacement"][1]
    with pytest.raises(ValueError, match="duplicate"):
        handoff.compare(reference, results)


@pytest.mark.parametrize("field", ["success", "clearance_m", "handoff_obs_sha256"])
def test_unchanged_specialized_phase_and_first_post_command_observation(handoff, field):
    row = jump(1, True)
    reference = {handoff.key(row): row}
    other = copy.deepcopy(row)
    other[field] = None
    with pytest.raises(ValueError, match="specialized phase"):
        handoff.compare(reference, dict(ordinary=[row], replacement=[other]))
    with pytest.raises(ValueError, match="recorded trial"):
        handoff.compare(reference, dict(ordinary=[other], replacement=[row]))


def test_keeps_rise_hold_and_later_walk_distinct(handoff):
    r = dict(
        clip="known",
        seed=0,
        damping="nominal",
        delay_ms=20,
        source_recovered=True,
        source_ticks=100,
        start_frame=0,
        floor_start=True,
        early_peak_nonfoot_load_n={},
        switch_tick=100,
        accepted_bridge=True,
        planned_forward_m=2,
        strict_hold=True,
        walk_commanded=True,
        walk_completed=True,
        walk_passed=True,
        ordinary_ticks=250,
        handoff_obs_sha256="same",
    )
    ref = {handoff.key(r): r}
    candidate = dict(r, walk_passed=False)
    scores = handoff.compare(ref, dict(ordinary=[r], replacement=[candidate]), ref)
    assert scores["relocated_subset"]["source_recovered"]["after"] == 1
    assert scores["total"]["strict_hold"]["after"] == 1
    assert scores["total"]["walk_passed"]["lost"] == 1
    candidate["switch_tick"] = 101
    with pytest.raises(ValueError, match="specialized phase"):
        handoff.compare(ref, dict(ordinary=[r], replacement=[candidate]), ref)


def test_actual_ordinary_calls_map_to_post_command_trials(handoff):
    class Tensor:
        def __init__(self, x):
            self.x = x

        def numpy(self):
            return np.array([self.x])

    tail = handoff.Tail(lambda obs: obs["q"].x)
    assert [tail({"q": Tensor(x)}) for x in (4, 5, 6)] == [4, 5, 6]
    a, b, c = {}, {}, {}
    tail.attach(a, 2)
    tail.attach(b, 0)
    tail.attach(c, 1)
    assert a["handoff_obs_sha256"] != c["handoff_obs_sha256"]
    assert b == dict(ordinary_ticks=0, handoff_obs_sha256=None)
    assert not tail.observations
    with pytest.raises(ValueError, match="actor calls"):
        tail.attach({}, 1)
