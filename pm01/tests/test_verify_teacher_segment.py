import hashlib
import json
from types import SimpleNamespace

import pytest

from pm01.verify_teacher_segment import scores, verify


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def segment(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    run = "https://wandb.ai/org/project/runs/"
    put(tmp_path / "recipe.json", dict(group="group", settings=dict(backend="isaac", updates=dict(teacher=8))))
    folder = tmp_path / "teacher"
    sha = put(folder / "last.pt", [4])
    put(folder / "update-4.pt", [4])
    put(folder / "segment-4.json", dict(updates=4, target=8, checkpoint_sha256=sha, wandb_url=run + "train"))
    put(folder / "progress.json", dict(updates=4))
    clips = [dict(key="train", source="t.csv", subject="x", split="train")]
    rows = []
    for clip, source in (("walk_180", "turn.csv"), ("walk2", "walk.bvh")):
        clips.append(dict(key=clip, source=source, subject="y", split="validation"))
        for start in ("reference", "official_stand"):
            for damping in ("sdk", "nominal"):
                for delay in (0, 20, 40):
                    rows.append(
                        dict(
                            clip=clip,
                            start=start,
                            damping=damping,
                            delay_ms=delay,
                            completed=clip == "walk2",
                            survival_s=4.0,
                        )
                    )
    library = put(tmp_path / "data/validation.pkl", [1])
    manifest = put(tmp_path / "data/manifest.json", dict(clips=clips))
    put(tmp_path / "prepared.json", {"data/validation.pkl": library, "data/manifest.json": manifest})
    measured, _ = scores(clips, rows)
    put(
        tmp_path / "sdk-4.json",
        dict(
            independent_test_used=False,
            teacher_sha256=sha,
            library_sha256=library,
            wandb=run + "sdk",
            cases=rows,
            scores=dict(teacher=measured),
        ),
    )
    return tmp_path


def test_report_uses_only_lafan_walks(segment):
    result = verify(segment, segment, [4])
    assert result["reports"]["4"]["walk40"] == dict(cases=4, completed=4)
    assert "wandb" not in result
    put(segment / "teacher/last.pt", [7])
    with pytest.raises(ValueError, match="Changed resume"):
        verify(segment, segment, [4])


@pytest.mark.parametrize("change", ["weights", "scores", "missing", "test"])
def test_reject_inconsistent_teacher_reports(segment, change):
    report = segment / "sdk-4.json"
    data = json.loads(report.read_text())
    if change == "weights":
        data["teacher_sha256"] = "other"
    elif change == "scores":
        data["scores"]["teacher"]["all"]["completed"] += 1
    elif change == "test":
        data["independent_test_used"] = True
    else:
        data["cases"].pop()
    put(report, data)
    with pytest.raises(ValueError):
        verify(segment, segment, [4])


def test_waits_for_matching_metrics_and_file_without_retraining(segment):
    report = segment / "sdk-4.json"
    recorded = json.loads(report.read_text())["scores"]["teacher"]
    values = {f"teacher/{k}/completed": r["completed"] for k, r in recorded.items()}
    waits = []

    def factory():
        def run(name):
            metrics = {"update": 4} if name.endswith("/train") else (values if waits else {})
            return SimpleNamespace(
                state="finished",
                group="group",
                summary=metrics,
                file=lambda name: SimpleNamespace(download=lambda **kw: report.open("rb")),
            )

        return SimpleNamespace(run=run)

    result = verify(segment, segment, [4], api_factory=factory, attempts=2, wait=waits.append)
    assert waits == [15] and result["attempts"] == 2
    assert len(result["previous_failures"]) == 1
    values["teacher/all/completed"] = -1
    with pytest.raises(ValueError, match="got -1"):
        verify(segment, segment, [4], api_factory=factory, attempts=2, wait=waits.append)
    assert waits == [15, 15]


def test_report_must_cover_actual_resume_weights(segment):
    changed = put(segment / "teacher/update-4.pt", ["different"])
    report = segment / "sdk-4.json"
    put(report, json.loads(report.read_text()) | {"teacher_sha256": changed})
    with pytest.raises(ValueError, match="differs from resume"):
        verify(segment, segment, [4])


def test_paired_changes_preserve_both_gains_and_losses_across_row_order(segment):
    report = json.loads((segment / "sdk-4.json").read_text())
    clips = json.loads((segment / "data/manifest.json").read_text())["clips"]
    # One gain and one loss can leave the total unchanged.
    for row in report["cases"]:
        if row["start"] == "reference" and row["damping"] == "sdk" and row["delay_ms"] == 40:
            row["completed"] = not row["completed"]
            row["survival_s"] -= 1
    report["cases"].reverse()
    report["scores"]["teacher"], _ = scores(clips, report["cases"])
    report["teacher_sha256"] = "parent"
    base = segment / "parent.json"
    put(base, report)
    result = verify(segment, segment, [4], baseline=base)
    paired = result["reports"]["4"]["paired"]
    assert paired["baseline_sha256"] == "parent"
    groups = paired["groups"]
    assert groups["all"]["before"] == groups["all"]["after"] == 12
    assert groups["all"]["gained"] == groups["all"]["lost"] == 1
    assert groups["LAFAN_walk"]["by_delay_ms"]["40"]["gained"] == 1
    assert groups["LAFAN_walk"]["by_delay_ms"]["40"]["mean_delta_s"] == 0.25
    assert groups["BONES"]["by_delay_ms"]["40"]["lost"] == 1
    assert groups["official_stand"]["lost"] == groups["official_stand"]["gained"] == 0


@pytest.mark.parametrize("field", ["library_sha256", "independent_test_used", "cases", "scores"])
def test_reject_invalid_baseline(segment, field):
    report = json.loads((segment / "sdk-4.json").read_text())
    if field == "cases":
        report["cases"][0] = report["cases"][1]
    elif field == "scores":
        report["scores"]["teacher"]["all"]["completed"] += 1
    else:
        report[field] = True
    put(segment / "baseline.json", report)
    with pytest.raises(ValueError):
        verify(segment, segment, [4], baseline=segment / "baseline.json")


def test_separate_validated_student_directory(segment):
    import torch

    from pm01.paths import digest, read
    from pm01.select_teacher import branch, check_selection
    from pm01.sources import G1_SHA

    parent = segment / "parent"
    parent.mkdir()
    (parent / ".lock").touch()
    for name in ("recipe.json", "teacher", "data", "prepared.json"):
        (segment / name).rename(parent / name)
    recipe = read(parent / "recipe.json")
    recipe["settings"]["g1_sha256"] = G1_SHA
    put(parent / "recipe.json", recipe)
    prepared = read(parent / "prepared.json")
    for path in ("assets/g1_policy.pt", "data/train.pkl"):
        prepared[path] = put(parent / path, [1])
    put(parent / "assets/sdk_drive.json", {})
    put(parent / "prepared.json", prepared)
    checkpoint = parent / "teacher/update-2.pt"
    torch.save(dict(policy={"a": 1}, critic={"v": 1}, updates=2, scheduler={"last_epoch": 2}), checkpoint)
    out = segment / "student"
    report = segment / "sdk-4.json"
    with pytest.raises(ValueError, match="different teacher"):
        branch(parent, out, 2, report)
    put(report, read(report) | {"teacher_sha256": digest(checkpoint)})
    before = {p: digest(p) for p in parent.rglob("*") if p.is_file()}
    branch(parent, out, 2, report)
    child = read(out / "recipe.json")
    assert child["group"] != recipe["group"]
    assert child["settings"]["updates"]["teacher"] == 2
    selected = check_selection(out, child)
    assert (selected["selected"], selected["trained"], selected["target"]) == (2, 4, 8)
    assert not (out / "teacher/complete.json").exists()
    with pytest.raises(ValueError, match="fresh directory"):
        branch(parent, out, 2, report)
    put(out / "teacher/last.pt", [0])
    with pytest.raises(ValueError, match="selected teacher weights"):
        check_selection(out, child)
    assert {p: digest(p) for p in parent.rglob("*") if p.is_file()} == before


def test_compare_student_against_validated_teacher(segment):
    from pm01.verify_teacher_segment import paired_changes

    report = json.loads((segment / "sdk-4.json").read_text())
    clips = json.loads((segment / "data/manifest.json").read_text())["clips"]
    student = dict(
        report, student_candidate_sha256="student", scores={"student_candidate": report["scores"]["teacher"]}
    )
    del student["teacher_sha256"]
    paired = paired_changes(clips, report, student)
    assert paired["candidate_sha256"] == "student"
    assert paired["groups"]["all"]["gained"] == paired["groups"]["all"]["lost"] == 0
