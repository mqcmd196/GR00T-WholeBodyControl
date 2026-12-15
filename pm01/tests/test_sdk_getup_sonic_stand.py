import pytest

from pm01.sdk_getup_sonic_stand import summarize


def test_promotion_needs_both_starts_and_each_prior_success():
    cases = []
    for key in range(14):
        for seed in (0, 1):
            measured = dict(
                seed=seed, strict_hold=True, task_hold=True, native_hold=False, hold=dict(source_recovered=True)
            )
            cases.append(
                dict(
                    group="roll" if key < 8 else "knee",
                    key=key,
                    measured=measured,
                    person="A416" if key == 0 else "other",
                    previous=[False] * 6,
                    standing_ticks=12,
                    transition=dict(tick=20),
                )
            )
    assert summarize(cases)["eligible"]
    cases[1]["measured"]["task_hold"] = False
    assert not summarize(cases)["eligible"]
    cases[1]["measured"]["task_hold"] = True
    cases[3]["previous"][-1] = True
    cases[3]["measured"]["task_hold"] = False
    assert summarize(cases)["losses"] == [[1, 1]]
    assert not summarize(cases)["eligible"]
    cases[1]["key"] = 14
    with pytest.raises(ValueError, match="both physical starts"):
        summarize(cases)
