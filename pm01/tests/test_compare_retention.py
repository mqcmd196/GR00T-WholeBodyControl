import csv
import json
from pathlib import Path
import shutil
import sys

import pytest

from pm01 import retention_trial
from pm01.compare_retention import compare, main, rank_eligible, review, review_factors
from pm01.pipeline import CONFIG, digest, read
from pm01.tests.test_pipeline import report
from pm01.tests.test_retention_trial import build_pipeline, save_checkpoint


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


def restarts(tmp_path, monkeypatch, arm, *, factors=None):
    clips, original, control, candidate = comparison()
    root, launch = build_pipeline(tmp_path, monkeypatch, clips=clips, original=original)
    from pm01.paths import write

    def train(command, *, env, **kwargs):
        folder = Path(env["PM01_STAGE_DIR"])
        spec = read(folder / "continuation.json")["inputs"]
        name = spec["arm"]
        reports = control if name == "control" else candidate.copy()
        if factors is not None and name == "delay":
            reports[22000] = report(bones=330, walk=44, walk40=11, daily=21, seconds=8)
        if factors is not None and name == "walk":
            reports[24000] = report(bones=325, walk=44, walk40=13, daily=18, seconds=8)
        for step, row in reports.items():
            path = folder / f"update-{step}.pt"
            save_checkpoint(path, step, weight=name)
            row = dict(row, teacher_sha256=digest(path), library_sha256=spec["prepared"]["data/validation.pkl"])
            write(folder / f"sdk-{step}.json", row)
        shutil.copyfile(folder / "update-24000.pt", folder / "last.pt")
        write(folder / "complete.json", dict(updates=24000))

    monkeypatch.setattr(retention_trial.subprocess, "run", train)
    for name in ("control", arm):
        launch(name, prepare=False)
        if name in ("control", "retain"):
            folder = tmp_path / name
            complete = read(folder / "complete.json")
            complete.pop("continuation_sha256")
            for step, sha in complete.pop("checkpoints_sha256").items():
                write(folder / f"check-{step}.json", dict(weights=dict(update=int(step), sha256=sha)))
            write(folder / "complete.json", complete)
    if factors is not None:
        for name in ("delay", "walk", "walk_delay"):
            launch(name, prepare=False, out=factors / name)
    return root, tmp_path / "control", tmp_path / arm


@pytest.mark.parametrize("arm", ["retain", "delay", "walk", "walk_delay"])
def test_comparison_cli_records_candidate_and_preserves_gate(tmp_path, monkeypatch, arm):
    root, control, candidate = restarts(tmp_path, monkeypatch, arm)
    output = tmp_path / "summary.json"
    args = ["compare", "--pipeline", str(root), "--control", str(control), "--retain", str(candidate)]
    if arm != "retain":
        args.extend(["--arm", arm])
        with pytest.raises(ValueError, match="Unmatched restart"):
            review(root, control, candidate)
    monkeypatch.setattr(sys, "argv", [*args, "--out", str(output)])
    main()
    actual = read(output)
    expected = json.loads(json.dumps(compare(*comparison())))
    for key in ("metrics", "teacher_gates"):
        assert set(actual[key]) == {"original", "control", arm}
        assert actual[key][arm] == expected[key]["retain"]
    assert actual["retention_checks"] == expected["retention_checks"]
    assert actual["supports_followup"] and not actual["automatic_promotion"]


def test_review_requires_matched_inputs_for_both_arms(tmp_path, monkeypatch):
    root, control, candidate = restarts(tmp_path, monkeypatch, "walk")
    for folder, change in (
        (control, dict(arm="retain")),
        (candidate, dict(arm="delay")),
        (control, dict(prepared={})),
        (candidate, dict(recipe={})),
        (candidate, dict(target=22000)),
        (control, dict(parent="other")),
    ):
        path = folder / "continuation.json"
        original = path.read_bytes()
        plan = read(path)
        plan["inputs"].update(change)
        path.write_text(json.dumps(plan))
        with pytest.raises(ValueError, match="Unmatched restart"):
            review(root, control, candidate, arm="walk")
        path.write_bytes(original)


@pytest.mark.parametrize(
    "source, destination, step, error",
    [
        ("delay", "delay", 22000, "Invalid teacher or scheduler"),
        ("control", "delay", 20000, "Changed trial checkpoints"),
        ("delay", "control", 20000, "Changed checkpoint"),
    ],
)
def test_review_rejects_replaced_weights_even_with_matching_report(
    tmp_path, monkeypatch, source, destination, step, error
):
    root, control, candidate = restarts(tmp_path, monkeypatch, "delay")
    for prefix, suffix in (("update", "pt"), ("sdk", "json")):
        shutil.copyfile(
            tmp_path / source / f"{prefix}-{step}.{suffix}",
            tmp_path / destination / f"{prefix}-20000.{suffix}",
        )
    with pytest.raises(ValueError, match=error):
        review(root, control, candidate, arm="delay")


def test_factor_order_uses_both_late_checkpoints_and_keeps_both_gates():
    args = comparison()
    rows = {a: compare(*args, arm=a) for a in ("walk_delay", "walk", "delay")}
    assert rank_eligible(json.loads(json.dumps(rows))) == ["delay", "walk", "walk_delay"]
    args[-1][22000] = report(bones=313, walk=43, walk40=12, daily=19, seconds=8)
    args[-1][24000] = report(bones=350, walk=50, walk40=18, daily=26, seconds=9)
    rows["delay"] = compare(*args, arm="delay")
    assert rank_eligible(rows) == ["walk", "walk_delay", "delay"]
    args[-1][22000] = report(bones=350, walk=46, walk40=10, daily=22, seconds=8)
    rows["walk"] = compare(*args, arm="walk")
    assert rank_eligible(rows) == ["walk_delay", "delay"]
    rows["walk"]["supports_followup"] = True
    with pytest.raises(ValueError, match="Inconsistent"):
        rank_eligible(rows)


def test_factor_order_rejects_incomplete_or_mismatched_controls():
    args = comparison()
    rows = {a: compare(*args, arm=a) for a in ("walk_delay", "walk", "delay")}
    with pytest.raises(ValueError, match="three factor"):
        rank_eligible({"delay": rows["delay"]})
    rows["walk"]["metrics"]["control"][22000]["total"] += 1
    with pytest.raises(ValueError, match="validation baselines"):
        rank_eligible(rows)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    factors = tmp_path / "factors"
    root, control, retain = restarts(tmp_path, monkeypatch, "retain", factors=factors)
    parent = digest(root / "direct/teacher/update-18000.pt")

    def exposure(folder, arm, parent_sha):
        assert folder == factors / arm and parent_sha == parent
        return {"arm": arm}

    monkeypatch.setattr("pm01.retention_exposure.audit_exposure", exposure)
    return root, control, retain, factors


def test_factor_cli_replays_raw_trials_and_refuses_overwrite(experiment, tmp_path, monkeypatch):
    root, control, retain, factors = experiment
    output = tmp_path / "audit.json"
    (factors / "verified.json").write_text('{"eligible":["delay"],"candidate":"delay"}')
    (retain.parent / "verified.json").write_text('{"supports_followup":false}')
    args = ["compare", "--pipeline", str(root), "--control", str(control), "--retain", str(retain)]
    monkeypatch.setattr(sys, "argv", [*args, "--factors", str(factors), "--out", str(output)])
    main()
    result = read(output)
    assert result["retain"] == json.loads(json.dumps(review(root, control, retain)))
    assert result["retain"]["supports_followup"]
    assert result["eligible"] == ["walk_delay"] and result["candidate"] == "walk_delay"
    assert not result["automatic_promotion"] and not result["independent_test_used"]
    comparisons = result["comparison"]
    assert comparisons["delay"]["teacher_gates"]["delay"]["continue_teacher"]
    assert not comparisons["delay"]["retention_checks"]["walk40"]
    assert not comparisons["walk"]["teacher_gates"]["walk"]["continue_teacher"]
    assert all(comparisons["walk"]["retention_checks"].values())
    for arm in ("delay", "walk", "walk_delay"):
        assert comparisons[arm]["metrics"]["control"] == result["retain"]["metrics"]["control"]
        assert result["exposure"][arm] == {"arm": arm}
        for step in ("20000", "22000", "24000"):
            change = result["changes_from_retain"][arm][step]
            assert change["baseline_sha256"] == digest(retain / f"update-{step}.pt")
            assert change["candidate_sha256"] == digest(factors / arm / f"update-{step}.pt")
            if arm != "walk_delay":
                contrast = result["other_contrasts"][f"{arm}__walk_delay"][step]
                assert contrast["baseline_sha256"] == change["candidate_sha256"]
                assert contrast["candidate_sha256"] == digest(factors / "walk_delay" / f"update-{step}.pt")
    output.write_text("preserve")
    with pytest.raises(FileExistsError):
        main()
    assert output.read_text() == "preserve"
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--arm", "walk"])
    with pytest.raises(SystemExit):
        main()


def test_factor_review_requires_original_pair_and_all_matching_trials(experiment):
    root, control, retain, factors = experiment
    for missing in (control, retain, factors / "walk_delay"):
        with pytest.raises(ValueError, match=f"Missing {missing.name} trial"):
            moved = missing.rename(missing.with_suffix(".away"))
            review_factors(*experiment)
        moved.rename(missing)
    with pytest.raises(ValueError, match="Unmatched restart"):
        review_factors(root, control, factors / "delay", factors)
    shutil.copyfile(factors / "walk/sdk-22000.json", factors / "delay/sdk-22000.json")
    with pytest.raises(ValueError, match="Changed teacher weights"):
        review_factors(*experiment)


def test_factor_review_rejects_nonvalidation_in_original_pair(experiment):
    _, _, retain, _ = experiment
    report_path = retain / "sdk-20000.json"
    report_path.write_text(json.dumps(dict(read(report_path), independent_test_used=True)))
    with pytest.raises(ValueError, match="standalone"):
        review_factors(*experiment)
