import pytest

from pm01.floor_rehearsal_validation import GROUPS, MODES, summarize
from pm01.fresh_floor_geometry import candidates


def test_fresh_validation_excludes_entire_people_including_ancestry_and_previous_windows():
    def row(person, split="validation", take="safety_roll_180"):
        key = f"{take}__{person}"
        return dict(
            actor=person,
            take=take,
            key=key,
            source=f"clips/{key}.csv",
            split=split,
            locally_available=True,
            mirrored=False,
        )

    catalog = [row(f"A{i}") for i in range(6)] + [row("A8", "test"), row("A9", take="dance")]
    training = [dict(source="another__A0.csv"), dict(source="else", subject="A1")]
    donors = {"donor": {"people": ["A2"], "sources": ["else__A3.csv"]}}
    previous = {"results": {"window": {"subject": "A4"}}}
    assert [r["actor"] for r in candidates(catalog, training, donors, previous)] == ["A5"]
    with pytest.raises(ValueError, match="mixes splits"):
        candidates(catalog + [row("A5", "train", "walk")], training, donors, previous)


def test_repeated_windows_do_not_count_as_independent_people_or_recordings():
    def result(won):
        return dict(
            hold=dict(
                floor_start=True,
                strict_hold=won,
                early_peak_nonfoot_weight_fraction=0.25,
                early_peak_nonfoot_load_n={"LINK_ELBOW_PITCH_R": 100.0},
            ),
            first_failure={"tick": 2},
            task_hold=won,
            native_hold=False,
        )

    def entry(person, source):
        return dict(
            subject=person,
            source=source,
            checks=[
                dict(seed=seed, delay_ms=0, **{m: result(m == "planned") for m in MODES})
                for pair in GROUPS.values()
                for seed in pair
            ],
        )

    data = {"window1": entry("p", "x"), "window2": entry("p", "x")}
    a = summarize(data)
    assert not a["gate"]["eligible"] and a["counts"]["planned_task_hold"] == 8
    assert a["people"]["p"]["windows"] == 2 and len(a["recordings"]) == 1
    data["window3"] = entry("q", "y")
    assert summarize(data)["gate"]["eligible"]
    assert not summarize({})["gate"]["eligible"]
