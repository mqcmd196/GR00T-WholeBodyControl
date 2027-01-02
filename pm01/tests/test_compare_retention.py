import csv

import pytest

from pm01.compare_retention import compare
from pm01.pipeline import CONFIG
from pm01.tests.test_pipeline import report


def comparison():
    with (CONFIG / "motions.tsv").open() as stream:
        clips = [r for r in csv.DictReader(stream, delimiter="\t") if r["split"] in ("train", "validation")]
    original = {
        12000: report(bones=290, walk=42, walk40=11, daily=19, seconds=7.42),
        18000: report(bones=311, walk=43, walk40=13, daily=18, seconds=7.58),
    }
    control, retain = {}, {}
    for step in (20000, 22000, 24000):
        original[step] = report(bones=307, walk=37, walk40=11, daily=10, seconds=7.64)
        control[step] = report(bones=310, walk=41, walk40=12, daily=16, seconds=7.66)
        retain[step] = report(bones=314, walk=43, walk40=12, daily=19, seconds=7.69)
    return clips, original, control, retain


def test_restarts_use_their_own_control_and_original_gate():
    args = comparison()
    decision = compare(*args)
    assert decision["supports_followup"] and not decision["automatic_promotion"]
    assert not decision["teacher_gates"]["original"]["continue_teacher"]
    changes = decision["paired"][24000]
    assert changes["restart_effect"]["groups"]["LAFAN_walk"]["gained"] == 4
    assert changes["retention_effect"]["groups"]["LAFAN_walk"]["gained"] == 2
    assert changes["relative_to_parent"]["groups"]["all"]["before"] == 372


def test_retention_cannot_hide_regression_with_one_good_checkpoint():
    args = comparison()
    args[-1][22000] = report(bones=330, walk=44, walk40=11, daily=21, seconds=8)
    result = compare(*args)
    assert result["teacher_gates"]["retain"]["continue_teacher"]
    assert not result["retention_checks"]["walk40"] and not result["supports_followup"]


def test_retention_must_pass_unchanged_gate_and_use_matching_validation():
    args = comparison()
    args[-1][24000] = report(bones=325, walk=44, walk40=13, daily=18, seconds=8)
    result = compare(*args)
    assert all(result["retention_checks"].values())
    assert not result["supports_followup"]
    args[-1][22000]["independent_test_used"] = True
    with pytest.raises(ValueError, match="standalone"):
        compare(*args)
