"""Exercise the full recipe driver without allocating a GPU or starting a W&B run."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from pm01 import pipeline as pipe


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return pipe.digest(path)


def report(
    *, student=False, library="validation", weights="weights", walk=96, walk40=32, seconds=8, bones=370, daily=80
):
    with (pipe.CONFIG / "motions.tsv").open() as stream:
        clips = [r for r in csv.DictReader(stream, delimiter="\t") if r["split"] in ("train", "validation")]
    cases = []
    budgets = dict(bones=bones, daily=daily, walk=walk - walk40, walk40=walk40)
    for clip in clips:
        if clip["split"] != "validation":
            continue
        name = clip["key"]
        starts = ["reference", "official_stand"] if name.startswith("walk") else ["reference"]
        for start in starts:
            for damping in ("nominal", "sdk"):
                for delay in (0, 20, 40):
                    category = "bones" if clip["source"].endswith(".csv") else "daily"
                    if category == "daily" and name.startswith("walk"):
                        category = "walk40" if delay == 40 else "walk"
                    ok = budgets[category] > 0
                    budgets[category] -= 1
                    cases.append(
                        dict(
                            clip=name,
                            start=start,
                            damping=damping,
                            delay_ms=delay,
                            completed=ok,
                            survival_s=seconds,
                        )
                    )
    label = "student_candidate" if student else "teacher"
    return {
        "student_evaluation_sha256": None,
        "independent_test_used": False,
        "scores": {label: pipe.scores(clips, cases)[0]},
        "cases": cases,
        "wandb": None,
        label + "_sha256": weights,
        "library_sha256": library,
    }


def test_student_requires_both_updates_and_specific_motion_groups():
    good = report(student=True, walk=44, walk40=13, bones=317, daily=16)
    assert pipe.student_decision({7200: good, 8000: good})["recommend_ppo"]
    for key, failing in (
        ("total", report(student=True, walk=44, walk40=13, bones=316, daily=16)),
        ("duration", report(student=True, seconds=7.7)),
        ("walk", report(student=True, walk=43)),
        ("walk40", report(student=True, walk=45, walk40=12)),
        ("daily", report(student=True, daily=15)),
        ("bones", report(student=True, bones=315)),
    ):
        for i in (7200, 8000):
            decision = pipe.student_decision({7200: good, 8000: good, i: failing})
            assert not decision["recommend_ppo"] and not decision["checks"][str(i)][key]
    with pytest.raises(ValueError, match="both"):
        pipe.student_decision({8000: good})


def test_teacher_segments_use_the_matching_reference():
    a, b, c = [report(bones=x, seconds=t, walk=60) for x, t in [(320, 6), (330, 7), (340, 8)]]
    assert pipe.teacher_decision({4000: a, 8000: b, 12000: c})["continue_teacher"]
    assert pipe.teacher_decision({12000: a, 18000: b, 24000: c})["continue_teacher"]
    # Improved overall but a loss in 40 ms walks at the midpoint.
    bad = report(walk=60, walk40=31, bones=330, seconds=7)
    decision = pipe.teacher_decision({24000: a, 30000: bad, 36000: c})
    assert not decision["continue_teacher"]
    assert not decision["checks"]["walk40"] and decision["checks"]["completed"]
    assert not pipe.teacher_decision({24000: a, 30000: c, 36000: b})["continue_teacher"]


def test_reject_unmatched_or_untrusted_results():
    good = report(student=True)
    for bad in (
        dict(good, independent_test_used=True),
        dict(good, library_sha256="other"),
        dict(good, cases=good["cases"][:-1]),
        dict(good, student_evaluation_sha256="combined"),
        dict(good, scores={"student_candidate": {}}),
    ):
        with pytest.raises(ValueError):
            pipe.student_decision({7200: good, 8000: bad})


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / "pipeline"
    monkeypatch.setenv("PM01_WORK", str(root / "student"))
    monkeypatch.setenv("WANDB_RUN_ID", "parent-run")

    def launch(*args, first=False):
        opts = ["pm01.pipeline", "--work", str(root)]
        if first:
            opts += [
                "--bones",
                str(tmp_path),
                "--lafan",
                str(tmp_path / "archive.zip"),
                "--smpl-dir",
                str(tmp_path),
                "--no-wandb",
            ]
        monkeypatch.setattr(sys, "argv", opts + list(args))
        pipe.main()

    return root, launch


def test_pipeline_freezes_the_training_plan(run, monkeypatch):
    root, launch = run
    calls = []

    def stub(self, args):
        assert "WANDB_RUN_ID" not in self.env
        calls.append(self.options)

    monkeypatch.setattr(pipe.Pipeline, "run", stub)
    launch(
        "--through",
        "teacher",
        "--teacher-until",
        "12000",
        "--teacher-end",
        "24000",
        "--teacher-target",
        "48000",
        "--select-teacher",
        "18000",
        first=True,
    )
    launch()
    assert calls[0] == calls[1] and calls[0]["select_teacher"] == 18000
    with pytest.raises(ValueError, match="differ"):
        launch("--select-teacher", "20000")
    with pytest.raises(ValueError, match="within"):
        launch("--through", "teacher", "--teacher-until", "36000")
    with pytest.raises(ValueError, match="pause-before"):
        launch("--pause-before-sdk")
    plan = pipe.read(root / "pipeline.json")
    plan["source_sha256"]["learning.py"] = "changed"
    put(root / "pipeline.json", plan)
    with pytest.raises(ValueError, match="Changed pipeline record"):
        launch()


def test_checks_only_never_starts_gpu_or_preparation(run, monkeypatch):
    _, launch = run
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected training"))
    with pytest.raises(ValueError, match="sdk-only"):
        launch("--sdk-only", first=True)


def fake_teacher(root, monkeypatch, *, interrupt=False, metrics=None):
    work = root / "direct"
    calls = []
    with (pipe.CONFIG / "motions.tsv").open() as stream:
        clips = [r for r in csv.DictReader(stream, delimiter="\t") if r["split"] in ("train", "validation")]

    def fake(cmd, **kw):
        module = cmd[cmd.index("-m") + 1]

        def arg(k):
            return cmd[cmd.index(k) + 1]

        if module == "pm01":
            calls.append(arg("--through"))
            assert arg("--teacher-updates") == "48000"
            if arg("--through") == "prepare":
                put(
                    work / "recipe.json",
                    dict(group="group", settings=dict(backend="isaac", updates=dict(teacher=48000))),
                )
                prepared = {
                    k: put(work / k, []) for k in ("data/train.pkl", "data/validation.pkl", "assets/g1_policy.pt")
                }
                prepared["data/manifest.json"] = put(work / "data/manifest.json", dict(clips=clips))
                put(work / "prepared.json", prepared)
                put(work / "assets/sdk_drive.json", {})
                return
            end = int(arg("--teacher-until"))
            assert kw["env"]["PM01_KEEP_EVERY"] == ("4000" if end == 12000 else "2000")
            for k in pipe.teacher_steps(end):
                put(work / "teacher" / f"update-{k}.pt", k)
            h = put(work / "teacher/last.pt", end)
            put(work / "teacher/progress.json", dict(updates=end))
            put(
                work / "teacher" / f"segment-{end}.json",
                dict(checkpoint_sha256=h, updates=end, target=48000, wandb_url=None),
            )
        else:
            assert module == "pm01.teacher_validation" and "--teacher-only" in cmd
            assert kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
            k = pipe.read(Path(arg("--checkpoint")))
            calls.append(k)
            if interrupt and k == 8000 and calls.count(8000) == 1:
                raise subprocess.CalledProcessError(1, cmd)
            values = dict(bones=300 + k // 1000, seconds=4 + k / 4000)
            values.update((metrics or {}).get(k, {}))
            put(
                Path(arg("--out")),
                report(
                    library=pipe.digest(work / "data/validation.pkl"),
                    weights=pipe.digest(Path(arg("--checkpoint"))),
                    **values,
                ),
            )

    monkeypatch.setattr(subprocess, "run", fake)
    return calls


def test_teacher_stop_restart_and_partial_validation(run, monkeypatch):
    root, launch = run
    work = root / "direct"
    calls = fake_teacher(root, monkeypatch, interrupt=True)
    until = ("--through", "teacher", "--teacher-until", "12000")
    launch(*until, "--pause-before-sdk", first=True)
    assert calls == ["prepare", "teacher"]
    with pytest.raises(subprocess.CalledProcessError):
        launch(*until, "--sdk-only")
    launch(*until, "--sdk-only")
    launch(*until)
    assert calls == ["prepare", "teacher", 4000, 8000, 8000, 12000]
    assert pipe.read(root / "receipts/teacher-12000.json")["decision"]["continue_teacher"]
    put(work / "teacher/update-4000.pt", 0)
    with pytest.raises(ValueError, match="Changed completed stage"):
        launch(*until)


def test_verified_teacher_gate_stop_survives_resume_and_rejects_corruption(run, monkeypatch):
    root, launch = run
    metrics = {
        4000: dict(bones=230, walk=38, walk40=10, daily=15),
        8000: dict(bones=260, walk=40, walk40=11, daily=17),
        12000: dict(bones=290, walk=42, walk40=12, daily=19),
        18000: dict(bones=311, walk=43, walk40=13, daily=18),
        24000: dict(bones=307, walk=37, walk40=12, daily=10),
    }
    receipt = root / "receipts/teacher-24000.json"
    with monkeypatch.context() as patch:
        calls = fake_teacher(root, patch, metrics=metrics)
        with pytest.raises(pipe.TeacherGateStop) as first:
            launch(first=True)
        assert "teacher-24000 completed and was verified" in str(first.value)
        assert "Failed continuation checks: completed, walk, daily." in str(first.value)
        assert str(receipt) in str(first.value)
        assert not pipe.read(receipt)["decision"]["continue_teacher"]
        expected = ["prepare", "teacher", *pipe.teacher_steps(12000), "teacher", *pipe.teacher_steps(24000)]
        assert calls == expected
        with pytest.raises(pipe.TeacherGateStop) as resumed:
            launch()
        assert str(resumed.value) == str(first.value)
        assert calls == expected
        assert not (root / "student").exists()

    # The command-line diagnostic preserves the unsuccessful exit status without a crash traceback.
    cmd = [sys.executable, "-B", "-m", "pm01.pipeline", "--work", str(root), "--sdk-only"]
    result = subprocess.run(cmd, cwd=pipe.PACKAGE.parent, capture_output=True, text=True)
    assert result.returncode == 1
    assert "PM01_TEACHER_GATE_STOP" in result.stderr and "Traceback" not in result.stderr
    assert str(first.value) in result.stderr

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("unexpected stage on resume"))
    original = pipe.read(receipt)
    put(receipt, dict(original, decision=dict(original["decision"], continue_teacher=True)))
    with pytest.raises(ValueError, match="Stale teacher decision"):
        launch()
    put(receipt, original)
    put(root / "direct/teacher/update-18000.pt", 0)
    with pytest.raises(ValueError, match="Changed completed stage teacher-24000"):
        launch()


@pytest.mark.parametrize("eligible", [True, False])
def test_branch_to_ppo_or_standalone_export(run, monkeypatch, eligible):
    root, launch = run
    calls = []

    def seed(self):
        put(self.student / "recipe.json", dict(group="g"))
        put(self.student / "prepared.json", {"data/validation.pkl": "library"})
        folder = self.student / "distill"
        for k in pipe.STUDENT_STEPS:
            h = put(folder / f"update-{k}.pt", k)
            n = 41 if not eligible and k == 8000 else 65
            put(
                root / "reports/distill" / f"sdk-{k}.json",
                report(student=True, weights=h, library="library", walk=n),
            )
        put(folder / "last.pt", 8000)
        put(folder / "complete.json", dict(updates=8000, wandb_url=None))

    def fake(cmd, **kw):
        stage = cmd[cmd.index("--through") + 1]
        calls.append(stage)
        assert cmd[cmd.index("--teacher-updates") + 1] == "30000"
        if stage == "finetune":
            assert eligible
            put(root / "student/finetune/complete.json", dict(updates=6000))
            put(root / "student/finetune/last.pt", 6000)
            return
        assert stage == "evaluate" and ("--integrate-distilled" in cmd) != eligible
        if not eligible:
            assert Path(cmd[cmd.index("--integrate-distilled") + 1]) == root / "reports/distill/sdk-8000.json"
        for k in (
            "student/evaluation/complete.json",
            "student/evaluation/results.json",
            "student/evaluation/pm01.pt",
            "student/modes/complete.json",
        ):
            put(root / k, {})
        put(root / "arm/manifest.json", dict(sha256={}))

    monkeypatch.setattr(pipe.Pipeline, "prepare", lambda self: None)
    monkeypatch.setattr(pipe.Pipeline, "segment", lambda *a: dict(continue_teacher=True))
    monkeypatch.setattr(pipe.Pipeline, "branch", seed)
    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(pipe, "verify", lambda *a, **kw: dict(skipped=kw["distilled_only"]))
    launch("--through", "distill", first=True)
    assert not calls
    launch()
    launch()
    assert calls == (["finetune", "evaluate"] if eligible else ["evaluate"])
    assert pipe.read(root / "receipts/evaluate.json")["result"]["skipped"] != eligible
    original = pipe.read(root / "receipts/distill.json")
    original["decision"]["recommend_ppo"] = not eligible
    put(root / "receipts/distill.json", original)
    with pytest.raises(ValueError, match="Stale PPO"):
        launch()
