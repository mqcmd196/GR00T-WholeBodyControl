import numpy as np
import pytest


def test_quaternion_error_is_sign_invariant(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_drive_replay import compare_states

    reference = [dict(quat=[1, 0, 0, 0], root=[0, 0, 0], joint=[0], landmarks=[[0, 0, 0]])]
    actual = {k: [v] for k, v in reference[0].items()}
    actual["quat"] = [[-1, 0, 0, 0]]
    assert compare_states(reference, actual)["angle_deg"] == [0]
    actual["quat"] = [[0, 0, 0, 0]]
    with pytest.raises(ValueError, match="unit"):
        compare_states(reference, actual)


def test_both_delays_and_successful_controls_are_required(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_drive_comparison import summarize

    cases = [
        dict(source=f"{g}{i}", group=g, delay_ms=ms)
        for g, n in (("roll", 4), ("failed_floor", 2), ("successful_floor", 1))
        for i in range(n)
        for ms in (0, 40)
    ]

    def row(angle):
        return dict(
            errors={
                k: np.full(11, angle if k == "angle_deg" else 0.04)
                for k in ("angle_deg", "root_m", "joint_rms_rad", "landmark_max_m")
            }
        )

    base = [row(5) for c in cases]
    arm = [row(3) for c in cases]

    def score():
        return summarize(cases, {"implicit_5ms": base, "candidate": arm})["candidate"]

    assert score()["qualifies"]
    arm[1] = row(5)
    assert not score()["replicate"]
    arm[1] = row(3)
    arm[-2:] = [row(7), row(7)]
    assert not score()["preserve"]
