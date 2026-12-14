import pytest

from pm01.floor_linear_validation import summarize, validation_rows


def window(person, source, baseline=False, linear=True):
    checks = [
        dict(seed=s, delay_ms=ms, baseline=dict(task_hold=baseline), linear=dict(task_hold=linear))
        for s in (5553311, 5553312)
        for ms in (0, 40)
    ]
    return dict(subject=person, source=source, group="floor", checks=checks)


def test_multiple_starts_and_recordings_by_one_person_do_not_count_as_replication():
    results = {"a": window("p", "r1"), "b": window("p", "r1"), "c": window("p", "r2")}
    res = summarize(results)
    assert res["robust_new_recordings"] == ["r1", "r2"] and not res["eligible_for_command_distillation"]
    results["d"] = window("q", "r3")
    assert summarize(results)["eligible_for_command_distillation"]
    results["e"] = window("q", "r4", baseline=True, linear=False)
    assert not summarize(results)["eligible_for_command_distillation"]


def test_source_disjointness_includes_people_of_another_training_recording():
    panels = {
        "lafan": {"motions": [dict(key="fallAndGetUp1_subject4_floor50_600", split="validation", sha256="x")]}
    }
    out = validation_rows(panels, [], {"clips": []}, {})
    assert out[0]["source"] == "fallAndGetUp1_subject4.bvh" and out[0]["subject"] == "LAFAN_subject4"
    with pytest.raises(ValueError, match="overlap"):
        validation_rows(panels, [], {"clips": [dict(source="other_subject4.bvh")]}, {})
    fresh = {
        "exercise": dict(
            profile="floor-exercise-validation",
            motions=[dict(key="a", split="validation", subject="A217", source="q", sha256="x")],
        )
    }
    with pytest.raises(ValueError, match="overlap"):
        validation_rows(fresh, [], {"clips": [dict(source="different__A217.csv")]}, {})
