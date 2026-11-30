import numpy as np

from pm01.recorded_braking import find_transition
from pm01.run_stop import score


def test_fast_run_followed_by_stationary_hold():
    xy = np.zeros((701, 2))
    xy[:, 0] = np.minimum(np.arange(701), 450) * (2.1 / 50)
    assert score(xy, completed=True)["fast_and_stopped"]
    # A failure on the final tick still supplies all 701 positions.
    assert not score(xy, completed=False)["stopped"]
    assert score(xy[:600], completed=False)["hold_mean_speed_mps"] is None


def test_hold_uses_excursion_in_both_horizontal_axes():
    xy = np.zeros((701, 2))
    xy[600:651, 1] = np.linspace(0, 0.25, 51)
    xy[650:701, 1] = np.linspace(0.25, 0, 51)
    result = score(xy, completed=True)
    assert result["hold_max_excursion_m"] == 0.25
    assert not result["stopped"]


def test_recorded_braking_scores_the_recorded_direction():
    root = np.zeros((251, 3))
    root[:, 2] = 0.8
    root[:, 1] = -np.minimum(np.arange(251), 100) * (2.1 / 50)
    item = {"fps": 50, "root_trans_offset": root}
    transition = find_transition(item)
    assert transition["run_start_s"] == 0 and transition["hold_start_s"] == 2
    assert np.allclose(transition["heading"], [0, -1])
    result = score(
        root[:, :2], True, run_ticks=(0, 100), hold_ticks=(100, 200), heading=transition["heading"]
    )
    assert result["fast_and_stopped"]
    root[:, 2] = 0.4
    assert find_transition(item) is None
