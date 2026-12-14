from types import SimpleNamespace

import numpy as np

from pm01.knee_disturbance_curriculum import CHECK, desired_offsets, disturbed_targets, result_gate


def test_disturbance_replays_only_requested_suffix_on_bounded_joints():
    sdk = SimpleNamespace(mirror=np.eye(2), limits=(np.zeros(2), np.ones(2)))
    offsets = np.tile([2.0, 0.25], (5, 1))
    start = np.array([0.2, 0.4])
    short = disturbed_targets(sdk, start, np.zeros(2), offsets, False, 15)
    assert len(short) == 15 and np.all((short >= 0) & (short <= 1))
    np.testing.assert_allclose(short[-1], [1.0, 0.25])
    assert not disturbed_targets(sdk, start, np.zeros(2), offsets, False, 0)


def test_bilateral_motor_feedback_changes_side_with_lateral_error():
    w = np.ones((2, 8))
    a = desired_offsets(w, [0.1, 0.3], 0.2, [0.2, -0.1], 0.1, {"trunk": 0.2}, 0.4)
    b = desired_offsets(w, [0.1, -0.3], 0.2, [-0.2, -0.1], 0.1, {"trunk": 0.2}, -0.4)
    np.testing.assert_allclose(a, b[:, ::-1])
    assert np.max(np.abs(a)) <= 0.6


def test_confirmation_requires_reserved_person_paired_success_and_intact_knee_controls():
    rows = {
        who: dict(
            subject=who,
            cases=[
                dict(
                    seed=s,
                    candidate={"task_hold": True},
                    control_holds={m: False for m in ("search", "direct", "straight", "learned")},
                )
                for s in CHECK
            ],
        )
        for who in ("A234", "A416")
    }
    knees = {"a": [{"candidate": {"hold": {"strict_hold": True}}} for _ in range(12)]}
    assert result_gate(rows, knees)["eligible"]
    knees["a"][0]["candidate"]["hold"]["strict_hold"] = False
    assert not result_gate(rows, knees)["eligible"]
    knees["a"][0]["candidate"]["hold"]["strict_hold"] = True
    rows["A416"]["cases"][0]["candidate"]["task_hold"] = False
    rows["A416"]["cases"][0]["control_holds"]["direct"] = True
    gate = result_gate(rows, knees)
    assert not gate["eligible"] and gate["lost"] == [["A416", CHECK[0]]]
