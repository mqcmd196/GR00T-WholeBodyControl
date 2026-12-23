import json
import os
import sys
from types import SimpleNamespace

import pytest

from pm01 import __main__ as entry
from pm01.teacher_segments import record_end, stage_marker, teacher_target


@pytest.mark.parametrize(
    "stop,backend,through",
    [(0, "isaac", "teacher"), (13, "isaac", "teacher"), (4, "sdk", "teacher"), (4, "isaac", "evaluate")],
)
def test_reject_invalid_teacher_window(stop, backend, through):
    with pytest.raises(ValueError):
        teacher_target(12, stop, backend, through)


def test_failed_segment_does_not_finish_teacher(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    with pytest.raises(RuntimeError):
        record_end(tmp_path, 2, None, 3, 12)
    with pytest.raises(ValueError):
        stage_marker("finetune", 1, 2)
    assert not list(tmp_path.iterdir())


def test_recipe_resumes_absolute_teacher_targets_without_relaunching(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01 import paths, sources

    monkeypatch.setattr(paths, "WORK", tmp_path)
    monkeypatch.setattr(sources, "sdk_drive", lambda: None)
    monkeypatch.setattr(entry.os, "environ", os.environ.copy())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=lambda p, **kw: json.loads(p.read_text())))
    paths.write(tmp_path / "prepared.json", {})
    teacher = tmp_path / "teacher"
    calls = []

    def fake_launch(cmd, **kw):
        assert cmd[-1] == "pm01.ppo"
        count = OmegaConf.load(teacher / "train.yaml").algo.config.num_learning_iterations
        total = int(os.environ["PM01_TOTAL"])
        stop = int(os.getenv("PM01_TEACHER_SEGMENT", total))
        calls.append((count, stop, total))
        paths.write(teacher / "last.pt", dict(updates=stop))
        record_end(teacher, stop, "url", stop if stop < total else None, total)

    monkeypatch.setattr(entry, "subprocess", SimpleNamespace(run=fake_launch))
    args = [
        "pm01",
        "--work",
        str(tmp_path),
        "--bones",
        "bones",
        "--lafan",
        "lafan.zip",
        "--profile",
        "full",
        "--through",
        "teacher",
    ]
    for stop in (12000, 12000, 24000):
        monkeypatch.setattr(sys, "argv", [*args, "--teacher-until", str(stop)])
        entry.main()
        assert not (teacher / "complete.json").exists()
        assert paths.read(teacher / f"segment-{stop}.json")["checkpoint_sha256"] == paths.digest(
            teacher / "last.pt"
        )
        assert paths.read(tmp_path / "recipe.json")["settings"]["updates"]["teacher"] == 48000
    monkeypatch.setattr(sys, "argv", [*args, "--teacher-until", "12000"])
    with pytest.raises(ValueError):
        entry.main()
    monkeypatch.setattr(sys, "argv", args)
    original = (teacher / "last.pt").read_bytes()
    paths.write(teacher / "last.pt", {"updates": 24000, "policy": "changed"})
    with pytest.raises(ValueError, match="segment boundary"):
        entry.main()
    (teacher / "last.pt").write_bytes(original)
    entry.main()
    assert calls == [(12000, 12000, 48000), (12000, 24000, 48000), (24000, 48000, 48000)]
    assert paths.read(teacher / "complete.json")["updates"] == 48000
    assert not (tmp_path / "distill").exists()


def test_validate_before_students_exist(workdir_for_teacher, monkeypatch):
    from pm01 import paths, teacher_validation

    folder = workdir_for_teacher
    rows = [
        dict(clip="step", start="reference", damping=d, delay_ms=t, completed=t == 0, survival_s=1.0)
        for d in ("nominal", "sdk")
        for t in (0, 20, 40)
    ]
    monkeypatch.setattr(teacher_validation, "score_policy", lambda *_: rows)
    from contextlib import nullcontext

    run = SimpleNamespace(summary={}, url=None)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **kw: nullcontext(run)))
    import joblib

    monkeypatch.setattr(joblib, "load", lambda path: {"step": {}})
    out = folder / "scores.json"
    teacher_validation.compare(folder, out, 1, "local", True, folder / "weights", teacher_only=True)
    saved = paths.read(out)
    assert saved["student_evaluation_sha256"] is None and not saved["independent_test_used"]
    assert saved["scores"]["teacher"]["all"] == {"completed": 2, "cases": 6, "mean_s": 1.0}
    teacher_validation.compare(folder, out, 1, "local", True, folder / "weights", student=True, student_only=True)
    student = paths.read(out)
    assert student["student_evaluation_sha256"] is None
    assert student["student_candidate_sha256"] == saved["teacher_sha256"]
    assert student["scores"] == {"student_candidate": saved["scores"]["teacher"]}
    with pytest.raises(ValueError, match="student checkpoint"):
        teacher_validation.compare(folder, out, 1, "local", True, folder / "weights", student_only=True)
    rows.pop()
    with pytest.raises(ValueError, match="duplicate"):
        teacher_validation.compare(folder, out, 1, "local", True, folder / "weights", teacher_only=True)


@pytest.fixture
def workdir_for_teacher(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01 import paths

    monkeypatch.setattr(paths, "DATA", tmp_path / "data")
    paths.write(tmp_path / "recipe.json", {"group": "group"})
    paths.write(tmp_path / "weights", {})
    paths.write(
        paths.DATA / "manifest.json",
        dict(
            clips=[
                dict(key="a", subject="one", split="train", source="a.csv"),
                dict(key="step", subject="two", split="validation", source="step.csv"),
            ]
        ),
    )
    paths.write(paths.DATA / "validation.pkl", {})
    paths.write(
        tmp_path / "prepared.json",
        {"data/" + k: paths.digest(paths.DATA / k) for k in ("manifest.json", "validation.pkl")},
    )
    return tmp_path
