from types import SimpleNamespace

import numpy as np
import pytest

from pm01 import sdk_getup_fallback as fallback


def test_keep_primary_only_after_required_uninterrupted_support():
    ranks = [[25, 30], [150, 180], [24, 140], [100, 100]]
    assert fallback.fallback(ranks) == 0
    ranks[0] = [24, 190]
    assert fallback.fallback(ranks) == 1
    with pytest.raises(ValueError):
        fallback.fallback(ranks[:-1])


@pytest.mark.parametrize(("settled", "compare", "calls"), [(True, False, 1), (True, True, 4), (False, False, 4)])
def test_comparator_never_changes_committed_teacher(monkeypatch, settled, compare, calls):
    state = SimpleNamespace(qpos=np.zeros(31), qvel=np.zeros(30))
    visited = []

    def simulate(sdk, sim, index):
        visited.append(index)
        if index == 0:
            return [25 if settled else 0, 40]
        return [index * 40, 180]

    monkeypatch.setattr(fallback, "forecast", simulate)
    plan = fallback.decide(None, state, range(4), "nominal", compare=compare)
    assert visited == list(range(calls))
    assert plan["forecasts"] == (1 if settled else 4)
    assert plan["chosen"] == (0 if settled else 3)


def test_nominal_gain_must_extend_to_two_people_and_retain_knees():
    known = dict(nominal=dict(knee_strict=12, both=["A416", "A415"], losses=[]))
    probe = dict(primary=dict(rank=[4, 19, 8, 1060]), nominal=dict(rank=[7, 21, 11, 1193]))
    history = dict(known=known, probe=probe)
    primary = dict(roll_loaded=24, knee_strict=29)
    winner = dict(roll_loaded=26, knee_strict=29, roll_net_by_person={"a": 1, "b": 1})
    assert fallback.advance_allowed(history, dict(primary=primary, nominal=winner))
    for change in (dict(roll_net_by_person={"a": 2, "b": 0}), dict(knee_strict=28), dict(roll_loaded=24)):
        assert not fallback.advance_allowed(
            history, dict(primary=primary, nominal={**winner, **change}, rounded=winner)
        )
    known["nominal"]["losses"] = [["old", 1]]
    assert not fallback.advance_allowed(history, dict(primary=primary, nominal=winner))


def test_distinct_plant_outcomes_are_shared_only_when_decisions_coincide():
    ranks = [[40, 45], [121, 164], [95, 170], [95, 164]]
    decisions = {mode: dict(chosen=0, ranks=ranks) for mode in fallback.MODES}
    assert fallback.selected_indices(decisions) == {
        "primary": 0,
        "nominal": 0,
        "rounded": 0,
        "eager_nominal": 1,
        "eager_rounded": 1,
    }
    decisions["nominal"]["chosen"] = 1
    with pytest.raises(ValueError):
        fallback.selected_indices(decisions)
