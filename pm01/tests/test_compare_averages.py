import json
from pathlib import Path

import pytest

from pm01 import compare_averages as avg
from pm01.tests.test_compare_retention import comparison
from pm01.tests.test_pipeline import report


def example():
    clips, original, control, candidate = comparison()
    raw = {a: control.copy() for a in avg.SERIES}
    averaged = {a: {k: candidate[k].copy() for k in avg.LATE} for a in avg.SERIES}
    return clips, original, raw, averaged


def test_fixed_control_and_matched_control_are_separate():
    args = example()
    result = avg.summarize(*args)
    assert result["eligible"] == ["anchor18", "anchor20"]
    assert result["comparisons"]["averaged_control"]["eligible"] == []
    assert not result["automatic_promotion"] and not result["training"]
    assert result["within_series"]["anchor18"][22000]["motions"]["walk"]["before"] == 41
    args[-1]["anchor18"][22000] = report(walk=45, walk40=11, bones=320, daily=25)
    args[-1]["anchor20"][24000] = report(walk=46, walk40=14, bones=330, daily=18)
    assert avg.summarize(*args)["eligible"] == []


def test_invalid_reporting_and_test_input():
    args = example()
    del args[-1]["walk_delay"][22000]
    with pytest.raises(ValueError, match="two late"):
        avg.summarize(*args)
    args = example()
    args[-1]["anchor20"][22000]["independent_test_used"] = True
    with pytest.raises(ValueError, match="standalone"):
        avg.summarize(*args)


def test_build_never_crosses_series_or_looks_ahead(tmp_path, monkeypatch):
    def build(before, after, out, *, step, before_sha, after_sha):
        assert before == Path(out.parent.name) / str(step - 2000)
        assert after == Path(out.parent.name) / str(step)
        assert before_sha == str(before) and after_sha == str(after)
        return dict(step=step)

    monkeypatch.setattr(avg, "create_average", build)
    inputs = {a: {k: Path(a) / str(k) for k in avg.STEPS} for a in avg.SERIES}
    reports = {a: {k: dict(teacher_sha256=str(p)) for k, p in rows.items()} for a, rows in inputs.items()}
    values = avg.build_weights(tmp_path, inputs, reports, verify=False)
    assert all(list(v) == ["22000", "24000"] for v in values.values())


def test_report_binding_and_no_implicit_replay(tmp_path, monkeypatch):
    folder = tmp_path / "control"
    folder.mkdir()
    calls = []
    monkeypatch.setattr(avg.subprocess, "run", lambda command, **kw: calls.append(command))
    args = (tmp_path, "control", 22000, 2, "dry-run", True)
    path = avg.evaluate_one(*args)
    assert len(calls) == 1 and "--teacher-only" in calls[0] and "--no-wandb" in calls[0]
    with pytest.raises(FileExistsError):
        avg.evaluate_one(*args)
    path.write_text(json.dumps(report(weights="a", library="lib")))
    assert avg.evaluate_one(*args) == path and len(calls) == 1
    with pytest.raises(ValueError, match="Wrong averaged"):
        avg.audit_report(path, 22000, {"sha256": "bad"}, "lib")
    with pytest.raises(ValueError, match="Wrong averaged"):
        avg.audit_report(path, 22000, {"sha256": "a"}, "other")
    assert avg.audit_report(path, 22000, {"sha256": "a"}, "lib")[1]["walk"] == 96
