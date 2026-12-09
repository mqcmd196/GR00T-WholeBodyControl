import pytest


def test_named_support_must_repeat_on_opposite_link_at_each_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.mirror_lying_support import measured_pairs

    hip, shoulder = "LINK_HIP_ROLL_R", "LINK_SHOULDER_ROLL_L"
    cases = {
        "rise": {0: {hip: 8, shoulder: 1}, 5: {hip: 1, shoulder: 2}},
        "mirror_rise": {0: {"LINK_HIP_ROLL_L": 3, "LINK_SHOULDER_ROLL_R": 1},
                        5: {"LINK_HIP_ROLL_L": 3, shoulder: 1}},
    }
    assert measured_pairs(cases, "rise") == [hip]
    del cases["mirror_rise"][5]
    with pytest.raises(ValueError, match="same perturbed starts"):
        measured_pairs(cases, "rise")
