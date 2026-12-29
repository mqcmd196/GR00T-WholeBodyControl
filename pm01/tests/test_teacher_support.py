from itertools import product

import pytest

from pm01.teacher_support import horizon, select
from pm01.verify_teacher_segment import scores


def row(tick, done, start="reference"):
    return dict(
        clip="walk_A",
        start=start,
        damping="sdk",
        delay_ms=40,
        survival_s=tick / 50,
        completed=done,
        first_failure=None if done else {"reasons": ["foot_pos_xyz"]},
    )


def test_compare_on_the_failing_tick_in_either_direction():
    success = row(500, True)
    failed = row(341, False)
    assert horizon(success, failed) == horizon(failed, success) == 341
    assert horizon(success, row(500, False)) == 500
    assert horizon(success, success) is None
    assert horizon(failed, row(340, False)) is None
    with pytest.raises(ValueError, match="after end"):
        horizon(success, row(501, False))
    with pytest.raises(ValueError, match="Mismatched"):
        horizon(success, dict(failed, delay_ms=20))
    with pytest.raises(ValueError, match="Invalid SDK clock"):
        horizon(success, dict(failed, survival_s=6.819))
    with pytest.raises(ValueError, match="Invalid termination"):
        horizon(success, dict(failed, first_failure=None))


def test_standing_transition_stops_at_first_failure():
    def stand(tick, done=False):
        return row(tick, done, "official_stand")

    assert horizon(stand(100), stand(150)) == 100
    assert horizon(stand(151), stand(160)) == 150
    assert horizon(stand(341), stand(650, True)) == 341
    assert horizon(stand(650, True), stand(650, True)) == 150


def test_select_validation_stands_and_changed_lafan_without_bones_or_test():
    clips = [
        dict(key="other", subject="A", split="train", source="another.bvh"),
        dict(key="walk_A", subject="B", split="validation", source="walk.bvh"),
        dict(key="floor", subject="B", split="validation", source="floor.bvh"),
        dict(key="bones", subject="C", split="validation", source="bones.csv"),
    ]

    def report(changed):
        cases = []
        for clip, drive, delay in product(clips[1:], ("nominal", "sdk"), (0, 20, 40)):
            name = clip["key"]
            fail = changed and delay == 20 and drive == "sdk"
            case = row(300 if fail else 500, not fail)
            cases.append(dict(case, clip=name, damping=drive, delay_ms=delay))
            if name.startswith("walk"):
                cases.append(dict(case, clip=name, damping=drive, delay_ms=delay, start="official_stand"))
        return dict(
            independent_test_used=False,
            library_sha256="library",
            teacher_sha256=str(changed),
            student_evaluation_sha256=None,
            cases=cases,
            scores={"teacher": scores(clips, cases)[0]},
        )

    before, after = report(False), report(True)
    after["cases"].reverse()
    comparison, selected = select(clips, before, after)
    assert comparison["groups"]["all"]["lost"] == 4
    assert len(selected) == 8
    assert not any(k[0] == "bones" for k in selected)
    assert selected["floor", "reference", "sdk", 20][2] == 300
    with pytest.raises(ValueError, match="Only validation|Expected validation"):
        select(clips, before, dict(after, independent_test_used=True))
    with pytest.raises(ValueError, match="Different validation"):
        select(clips, before, dict(after, library_sha256="different"))
    with pytest.raises(ValueError, match="teacher-only"):
        select(clips, before, dict(after, student_evaluation_sha256="attached"))
