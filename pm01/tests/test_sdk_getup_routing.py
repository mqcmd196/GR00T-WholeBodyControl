import numpy as np
import pytest

from pm01.sdk_getup_routing import choose, qualifies, stationary_rank


def test_stationary_suffix_uses_pairwise_diameter_not_distance_from_end():
    xy = [[0.0, 0], [0.25, 0], [0.15, 0]]
    assert stationary_rank([True, True, True], xy) == [2, 3]
    assert stationary_rank([True, False, True], xy) == [1, 2]
    assert stationary_rank([True, True, False], xy) == [0, 2]
    assert stationary_rank([True, True], [[0, 0], [0.20, 0]]) == [2, 2]


def test_forecast_rank_requires_finite_paired_measurements():
    for xy in ([], [[0, 0], [0, 0]], [[np.nan, 0]]):
        with pytest.raises(ValueError):
            stationary_rank([True], xy)
    with pytest.raises(ValueError):
        choose([[0, 0]] * 3)
    with pytest.raises(ValueError):
        choose([[10, 9]] * 4)


def test_longer_stable_finish_wins_and_ties_preserve_order():
    assert choose([[5, 180], [6, 60], [6, 60], [4, 190]]) == 1
    assert choose([[6, 60], [6, 61], [4, 100], [0, 0]]) == 1
    assert choose([[0, 0]] * 4) == 0


def test_selection_cannot_substitute_rounded_or_ignore_a_single_regression():
    passed = dict(knee_strict=12, losses=[], both=["A416", "A415"])
    known = dict(nominal=passed, rounded=passed)
    probe = dict(primary=dict(rank=[4, 19, 8, 1060]), nominal=dict(rank=[5, 19, 8, 1060]))
    assert qualifies(known, probe)
    for change in (
        dict(knee_strict=11),
        dict(losses=[["roll", 1]]),
        dict(both=["A415", "A304"]),
        dict(both=["A416"]),
    ):
        assert not qualifies(dict(known, nominal={**passed, **change}), probe)
    assert not qualifies(known, dict(probe, nominal=probe["primary"]))


def test_history_is_keyed_by_motion_and_start_and_rejects_repeated_starts():
    from pm01.sdk_getup_routing import index_history

    rows = [dict(key=str(i), case=dict(seed=j), prior=[False]) for i in range(14) for j in range(2)]
    assert index_history(rows)["12", 1] == rows[25]
    with pytest.raises(ValueError):
        index_history(rows[:-1] + [rows[0]])
