from copy import deepcopy

import pytest

from pm01.compare_stand_entry import compare
from pm01.verify_teacher_segment import scores


def example():
    clips = [dict(key="train", source="train.csv", subject="t", split="train")]
    rows = []
    for clip, source in (("walk_side", "side.csv"), ("walk2", "walk2.bvh")):
        clips.append(dict(key=clip, source=source, subject="v", split="validation"))
        for start in ("reference", "official_stand"):
            for gain in ("sdk", "nominal"):
                for ms in (0, 20, 40):
                    rows.append(
                        dict(
                            clip=clip,
                            start=start,
                            damping=gain,
                            delay_ms=ms,
                            survival_s=10.0,
                            completed=True,
                            first_failure=None,
                        )
                    )
    return clips, dict(
        student_evaluation_sha256=None,
        student_candidate_sha256="old",
        library_sha256="validation",
        independent_test_used=False,
        cases=rows,
        scores=dict(student_candidate=scores(clips, rows)[0]),
    )


def test_prefix_and_completion_are_distinct():
    clips, baseline = example()
    candidate = deepcopy(baseline)
    candidate["student_candidate_sha256"] = "new"
    rows = candidate["cases"]
    rows.reverse()
    for row in rows:
        if row["start"] == "official_stand" and row["clip"] == "walk2" and row["delay_ms"] == 40:
            row.update(
                survival_s=3.0 if row["damping"] == "sdk" else 3.02,
                completed=False,
                first_failure=dict(reasons=["foot_pos_xyz"]),
            )
    candidate["scores"]["student_candidate"] = scores(clips, rows)[0]
    result = compare(clips, baseline, candidate)
    walk = result["standing"]["LAFAN_walk"]
    assert walk["entry"] == dict(before=6, after=5, gained=0, lost=1)
    assert walk["full"]["after"] == 4 and walk["full"]["lost"] == 2
    assert walk["by_delay_ms"]["40"]["early_reasons"] == [{}, {"foot_pos_xyz": 1}]
    assert walk["by_clip"]["walk2"]["trials"] == 6
    assert result["standing"]["BONES"]["full"]["after"] == 6
    assert result["groups"]["LAFAN_walk"]["after"] == 10


@pytest.mark.parametrize("bad", ["test", "checkpoint", "termination", "validation", "duplicate"])
def test_comparison_refuses_incompatible_inputs(bad):
    clips, report = example()
    other = deepcopy(report)
    if bad == "test":
        other["independent_test_used"] = True
    if bad == "checkpoint":
        other["student_evaluation_sha256"] = "paired"
    if bad == "termination":
        other["cases"][0]["first_failure"] = {"reasons": ["x"]}
    if bad == "validation":
        other["library_sha256"] = "other"
    if bad == "duplicate":
        other["cases"][0] = other["cases"][1]
    with pytest.raises(ValueError):
        compare(clips, report, other)
