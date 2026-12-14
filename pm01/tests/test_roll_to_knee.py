import numpy as np
import pytest

from pm01.roll_to_knee import CHECK, decision, donors_from_archive, motion_targets


def test_path_is_bounded_and_reaches_both_endpoints():
    a = np.array([0.0, 0.2])
    b = np.array([0.9, -0.4])
    lo = np.array([-1.0, -0.5])
    hi = np.ones(2)
    path = motion_targets(a, b, np.array([[3.0, -5.0], [-4.0, 9.0]]), lo, hi, 10)
    np.testing.assert_allclose(path[[0, -1]], [a, b])
    assert np.all(path >= lo - 1e-12) and np.all(path <= hi + 1e-12)
    np.testing.assert_allclose(path[[3, 6]], [[1, -0.5], [-1, 1]])
    with pytest.raises(ValueError):
        motion_targets(a, b, np.zeros((1, 2)), lo, hi)


def test_only_reproduced_knee_starts_are_considered_for_handoff():
    row = dict(key="kneeling_stop_demo", split="train")
    cases = [
        dict(
            clip=row["key"],
            controller="sonic",
            start_frame=0,
            delay_ms=0,
            damping="sdk",
            seed=seed,
            first_failure=None,
            strict_hold=True,
            upright_feet_only_ticks=100,
            early_peak_nonfoot_load_n={"LINK_KNEE_PITCH_R": 150},
        )
        for seed in (0, 267803)
    ]
    assert list(donors_from_archive([row], {"cases": cases})[0]) == [row["key"]]
    cases[1]["strict_hold"] = False
    with pytest.raises(ValueError):
        donors_from_archive([row], {"cases": cases})


def test_approach_requires_shared_gains_and_preserves_both_controls():
    def row(person, won):
        return dict(
            subject=person,
            cases=[
                dict(
                    seed=s,
                    **{
                        m: dict(reset=str(s), task_hold=won and m == "learned")
                        for m in ("direct", "straight", "learned")
                    },
                )
                for s in CHECK
            ],
        )

    rows = {"a": row("p", True), "b": row("q", True), "c": row("reserved", False)}
    assert not decision(rows, "reserved")["eligible"]
    rows["c"] = row("reserved", True)
    assert decision(rows, "reserved")["eligible"]
    rows["a"]["cases"][0]["direct"]["task_hold"] = True
    rows["a"]["cases"][0]["learned"]["task_hold"] = False
    assert not decision(rows, "reserved")["eligible"]
