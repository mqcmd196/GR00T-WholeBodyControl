import numpy as np

from pm01.sdk_getup_preview import COPIES, ROUTES, WINDOW, planning_starts, ranks, support_transfer


def test_scored_pose_is_separate_and_out_of_range_joint_does_not_jump():
    q = np.array([1.7, 0.1, 0.2])
    starts = list(planning_starts(q, [0, 1], (np.array([-1, -1]), np.ones(2))))
    assert len({s.tobytes() for s in [q, *starts]}) == COPIES + 1
    assert all(0 <= q[0] - s[0] <= 0.01 and s[2] == q[2] for s in starts)


def test_standing_score_counts_drift_and_uses_worst_start():
    stable = np.ones((WINDOW, len(ROUTES), COPIES), bool)
    xy = np.zeros((*stable.shape, 2))
    xy[-1, 0, 0, 0] = 0.21
    stable[0, 1, 0] = False
    ranking, _, _ = ranks(stable, xy)
    assert ranking[2] == ranking[3] and ranking[2] > ranking[0] > ranking[1]


def test_switch_requires_supported_feet_and_unloaded_upper_body():
    assert support_transfer(np.array([0, 0.02, 0.1, 0.05, 0.31]))
    assert not support_transfer(np.array([0, 0.06, 0.1, 0.05, 0.31]))
    assert not support_transfer(np.array([0, 0.02, 0.1, 0.05, 0.29]))


def test_feedback_keeps_current_teacher_on_equal_replica_counts():
    from pm01.sdk_getup_feedback import SUPPORT_TICKS, select_backup

    stable = np.full((3, COPIES), WINDOW + SUPPORT_TICKS)
    drift = np.zeros(stable.shape)
    assert select_backup(2, stable, drift) == (2, [4, 4, 4])
    drift[0, 1] = 0.201
    stable[2, 2] -= 1
    assert select_backup(0, stable, drift) == (1, [3, 4, 3])
