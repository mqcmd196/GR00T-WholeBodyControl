import numpy as np
from omegaconf import OmegaConf

from pm01.floor_native_trajectory_search import local_windows, rank


def test_pulses_follow_late_failure_and_leave_hold_to_the_controller():
    windows = local_windows(90, 60)
    assert windows.shape == (90, 2)
    assert not windows[:33].any()
    assert tuple(windows.argmax(axis=0)) == (50, 62)
    for tick in (0, 60, 89, 150):
        w = local_windows(90, tick)
        assert np.all((w >= 0) & (w <= 1))
        assert not w[-1].any()
    np.testing.assert_array_equal(local_windows(90, 150), local_windows(90, 89))


def test_ranking_uses_real_survival_before_size_of_limit_breach():
    cfg = OmegaConf.create(
        {
            "manager_env": {
                "terminations": {
                    "foot_pos_xyz": {
                        "params": {
                            "threshold": 0.2,
                            "threshold_adaptive": True,
                            "root_height_threshold": 0.45,
                            "down_threshold": 0.3,
                        }
                    }
                }
            }
        }
    )
    case = dict(
        strict_hold=False,
        first_failure=dict(smoothed_z=0.32, errors={"foot_pos_xyz": 0.45}),
        survival_s=0.8,
        upright_feet_only_ticks=0,
    )
    assert np.isclose(rank(case, cfg)[-1], -1.5)
    later = dict(case, survival_s=0.82, first_failure=dict(smoothed_z=0.6, errors={"foot_pos_xyz": 0.45}))
    assert rank(later, cfg) > rank(case, cfg)
