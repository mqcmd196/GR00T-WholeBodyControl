from itertools import product

import pytest

from pm01.compare_stand_entry import passed_entry
from pm01.stand_training_positives import phase, report, training_sources


def test_original_training_walks_only():
    manifest = dict(
        clips=[
            dict(key="walk1", source="train.bvh", subject="A", split="train", weight=0.1),
            dict(key="sdk_stand_then_walk1", source="walk1", subject="A", split="train", weight=0.1),
            dict(key="walk_bones", source="bones.csv", subject="A", split="train", weight=0.05),
            dict(key="walk_held", source="held.bvh", subject="B", split="validation", weight=0),
        ]
    )
    assert list(training_sources(manifest, 1)) == ["walk1"]
    with pytest.raises(ValueError, match="count"):
        training_sources(manifest, 2)
    for field in ("source", "subject"):
        saved = manifest["clips"][-1][field]
        manifest["clips"][-1][field] = manifest["clips"][0][field]
        with pytest.raises(ValueError, match="Overlapping"):
            training_sources(manifest, 1)
        manifest["clips"][-1][field] = saved


def example():
    geometry = {
        k: dict(ticks=650, audit=dict(accepted=k != "unsafe")) for k in ("held_up", "good", "late", "unsafe")
    }
    rows = []
    for key, policy, drive, delay in product(geometry, ("teacher", "student"), ("sdk", "nominal"), (0, 20, 40)):
        fail = None
        if (drive, delay) == ("nominal", 40):
            if key == "held_up" and policy == "teacher":
                fail = 2.0
            if key in ("good", "unsafe") and policy == "student":
                fail = 3.0
            if key == "late" and policy == "student":
                fail = 3.02
        row = dict(
            clip=key,
            policy=policy,
            damping=drive,
            delay_ms=delay,
            start="official_stand",
            completed=fail is None,
            survival_s=fail or 13.0,
            first_failure=None if fail is None else dict(reasons=["foot_pos_xyz"]),
        )
        rows.append(dict(**row, phase=phase(row), entry=passed_entry(row)))
    return rows, geometry


def test_both_damping_profiles_six_conditions_and_matching_student():
    rows, geom = example()
    data = report(rows[::-1], geom)
    summary = data["summary"]
    assert summary["entry"] == dict(teacher=23, student=22, teacher_only=2, student_only=1)
    assert summary["full"] == dict(teacher=23, student=21, teacher_only=3, student_only=1)
    assert summary["phases"]["teacher"] == dict(hold=1, complete=23)
    assert summary["phases"]["student"] == dict(transition=2, walk=1, complete=21)
    assert summary["by_delay_ms"]["40"]["entry"]["student"] == 6
    assert data["candidates"]["entry"] == dict(
        teacher_all_six=["good", "late", "unsafe"], student_gap=["good", "unsafe"], gap_geometry_pass=["good"]
    )
    assert data["candidates"]["full"]["gap_geometry_pass"] == ["good", "late"]


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "duplicate",
        "wrong_clip",
        "unexpected_start",
        "truncated",
        "bad_flag",
        "bad_time",
        "wrong_policy",
    ],
)
def test_corrupt_condition_rejected(issue):
    rows, geom = example()
    if issue == "missing":
        rows.pop()
    if issue == "duplicate":
        rows.append(rows[-1])
    if issue == "wrong_clip":
        geom.pop("late")
    if issue == "wrong_policy":
        rows[0]["policy"] = "other"
    if issue == "unexpected_start":
        rows[0]["start"] = "reference"
    if issue == "truncated":
        rows[0]["survival_s"] = 3
    if issue == "bad_time":
        rows[0]["survival_s"] = 3.001
    if issue == "bad_flag":
        rows[0]["entry"] = False
    with pytest.raises(ValueError):
        report(rows, geom)
