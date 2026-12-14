import os

import numpy as np
import pytest

from pm01.roll_righting_feedback import (
    BOUND,
    CHECK_SEEDS,
    SHAPE,
    gate,
    response,
    split_recordings,
    stages,
    write_frozen,
)


def test_feedback_is_bounded_and_exchanges_sides_when_inputs_are_reflected():
    x = np.random.default_rng(312).normal(size=SHAPE)
    up = np.array([0.2, -0.9, 0.27])
    load = np.array([0.9, 0.3, 0.2, 0.6])
    out = response(x, up, load)
    np.testing.assert_allclose(response(x, up * [1, -1, 1], load[[1, 0, 3, 2]]), out[:, ::-1])
    assert abs(out).max() <= BOUND
    assert np.array_equal(response(np.zeros(SHAPE), up, load), np.zeros_like(out))
    assert (
        stages([[0.7, 1, 0, 0, 0.5, 0.5]] * 25)["terminal_quality"]
        > stages([[0.7, 0, 1, 0, 0, 0]] * 25)["terminal_quality"]
    )


def test_split_and_gate_require_two_people_including_the_person_excluded_from_fit():
    rows = [
        dict(split="train", family="floor", source=f"{k}__{p}.csv", key=k, subject=p)
        for k, p in (("z", "p1"), ("a", "p1"), ("b", "p2"), ("c", "p3"))
    ]
    assert split_recordings(rows) == (["a", "b"], "p3")
    with pytest.raises(ValueError):
        split_recordings([*rows, dict(rows[-1], split="validation")])

    def entry(p, works):
        return dict(
            subject=p,
            cases=[
                dict(
                    seed=s,
                    baseline=dict(reset=str(s), task_hold=False),
                    candidate=dict(reset=str(s), task_hold=works),
                )
                for s in CHECK_SEEDS
            ],
        )

    r = {"x": entry("p1", True), "y": entry("p2", True), "z": entry("p3", False)}
    assert not gate(r, "p3")["eligible"]
    r["z"] = entry("p3", True)
    assert gate(r, "p3")["eligible"]
    r["x"]["cases"][0]["baseline"]["task_hold"] = True
    r["x"]["cases"][0]["candidate"]["task_hold"] = False
    assert not gate(r, "p3")["eligible"]


def test_resume_preserves_the_original_selection_time(tmp_path):
    f = tmp_path / "selected.json"
    write_frozen(f, dict(weights=[0.5]))
    os.utime(f, ns=(1000, 1000))
    write_frozen(f, dict(weights=[0.5]))
    assert f.stat().st_mtime_ns == 1000
    with pytest.raises(ValueError):
        write_frozen(f, dict(weights=[0.6]))
