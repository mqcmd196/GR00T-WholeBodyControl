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
