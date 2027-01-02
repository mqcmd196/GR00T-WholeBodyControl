from copy import deepcopy
import json
import sys

import pytest

from pm01 import compare_anchors, retention_trial
from pm01.pipeline import read
from pm01.retention_exposure import audit_exposure
from pm01.tests.test_compare_retention import comparison, restarts
from pm01.tests.test_pipeline import report


def make_receipts(folder, arm, parent="common", anchor=None):
    start = 20000 if anchor else 18000
    for step in (start + 1, *range(start + 100, 24001, 100)):
        n = step - start
        row = dict(
            arm=arm,
            update=step,
            parent_updates=start,
            parent=parent,
            retention_weight=0.1,
            batches=20 * n,
            walk_frames=6000 * n,
            other_frames=6000 * n,
            bones_frames=12576 * n,
            valid_frames=60000 * n,
            loss_sum=20 * n,
            frame_loss_sum=60000 * n,
        )
        if anchor:
            row.update(anchor=anchor, anchor_updates=18000 if arm == "anchor18" else 20000)
        for d in (0, 20, 40):
            row[f"frames_{d}ms"] = 8192 * n
            for g in ("walk", "other"):
                label = f"{g}_{d}ms"
                row[label + "_frames"] = 10000 * n
                row[label + "_error_sum"] = 10000 * n
                row[label + "_weight_sum"] = 0 if arm in ("walk", "walk_delay") and g == "other" else 20 * n / 6
        (folder / f"retention-{step}.json").write_text(json.dumps(row))


def test_nonoverlapping_counts_and_mask(tmp_path):
    make_receipts(tmp_path, "walk")
    report = audit_exposure(tmp_path, "walk", "common")
    assert len(report["receipt_sha256"]) == 61
    for k in ("20000", "22000", "24000"):
        row = report["windows"][k]
        assert row["updates"] == 2000 and row["rollout_frames"] == 49152000
        assert row["strata"]["other_40ms"]["weight_per_batch"] == 0
        assert row["strata"]["other_40ms"]["normalized_mse"] == 1
        assert row["strata"]["walk_20ms"]["rollout_frames"] == 4000000
    assert report["cumulative"]["24000"]["ppo_lafan_frames"] == 360000000


@pytest.mark.parametrize(
    "arm,key,value",
    [
        ("walk", "other_0ms_weight_sum", 1),
        ("walk_delay", "walk_20ms_error_sum", float("nan")),
        ("walk_delay", "walk_0ms_frames", 10001),
        ("delay", "walk_40ms_weight_sum", 1),
        ("delay", "other_40ms_error_sum", 100),
        ("delay", "parent", "different"),
        ("delay", "frames_20ms", 10000),
        ("delay", "batches", 19),
    ],
)
def test_reject_invalid_receipt_at_first_update(tmp_path, arm, key, value):
    make_receipts(tmp_path, arm)
    file = tmp_path / "retention-18001.json"
    row = read(file)
    row[key] = value
    file.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        audit_exposure(tmp_path, arm, "common")


@pytest.fixture
def sdk_reports(monkeypatch):
    # The shared synthetic scores have no SDK exit information. Supply real 50 Hz
    # timestamps and termination fields only for tests of the anchor audit.
    def with_exits(*, seconds, **kwargs):
        raw = report(seconds=round(seconds * 50) / 50, **kwargs)
        for row in raw["cases"]:
            row["first_failure"] = None if row["completed"] else {"reasons": ["anchor_pos"]}
        return raw

    monkeypatch.setattr("pm01.tests.test_compare_retention.report", with_exits)


def test_anchor_cli_and_wrong_label_source(tmp_path, monkeypatch, sdk_reports):
    root, control, walk = restarts(tmp_path, monkeypatch, "walk_delay")
    for arm in ("anchor18", "anchor20"):
        out = tmp_path / arm
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "trial",
                "--pipeline",
                str(root),
                "--arm",
                arm,
                "--project",
                "paired",
                "--parent",
                "20000",
                "--target",
                "24000",
                "--walk-delay",
                str(walk),
                "--out",
                str(out),
            ],
        )
        retention_trial.main()
        inputs = read(out / "continuation.json")["inputs"]
        make_receipts(out, arm, inputs["parent"], inputs["anchor"])
        # The synthetic trainer writes an extra 20k report. Only the common source should be read.
        (out / "sdk-20000.json").unlink()
    result = tmp_path / "audit.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "review",
            "--pipeline",
            str(root),
            "--control",
            str(control),
            "--walk-delay",
            str(walk),
            "--anchors",
            str(tmp_path),
            "--out",
            str(result),
        ],
    )
    compare_anchors.main()
    summary = read(result)
    assert summary["eligible"] == ["anchor18", "anchor20"]
    assert not summary["automatic_promotion"]
    assert list(summary["matched_label_effect"]) == ["22000", "24000"]
    assert len(summary["exposure"]["anchor20"]["receipt_sha256"]) == 41
    detail = summary["motion_changes"]
    assert len(detail["case_keys"]) == 108 and len(detail["failures"]) == 11
    for step in ("22000", "24000"):
        paired = detail["matched_label_effect"][step]
        assert paired["baseline"] == f"anchor18@{step}" and paired["candidate"] == f"anchor20@{step}"
        for arm in ("anchor18", "anchor20"):
            for name in ("control", "original", "walk_delay", "common20"):
                pair = detail["relative_to"][name][arm][step]
                assert pair["baseline"] == ("walk_delay@20000" if name == "common20" else f"{name}@{step}")
                assert pair["candidate"] == f"{arm}@{step}"
                assert {k: v["cases"] for k, v in pair["groups"].items()} == dict(
                    walk=96, walk40=32, sprint=12, sprint_rep0=6, sprint_rep1=6
                )
            vs_control = detail["relative_to"]["control"][arm][step]["groups"]
            official = summary["comparison"][arm]["paired"][step]["retention_effect"]["groups"]["LAFAN_walk"]
            for key in ("before", "after", "gained", "lost"):
                assert vs_control["walk"][key] == official[key]
                assert vs_control["walk40"][key] == official["by_delay_ms"]["40"][key]
            progress = detail["late_progress"][arm]
            assert progress["baseline"] == f"{arm}@22000" and progress["candidate"] == f"{arm}@24000"
    with pytest.raises(FileExistsError):
        compare_anchors.main()
    corrupt = tmp_path / "anchor20/retention-23200.json"
    corrupt.write_text(json.dumps(dict(read(corrupt), anchor="mismatch")))
    with pytest.raises(ValueError, match="Wrong action source"):
        compare_anchors.main()


@pytest.fixture
def motion_inputs(sdk_reports):
    clips, original, control, walk = comparison()
    return (
        clips,
        original,
        dict(control=control, walk_delay=walk, anchor18=deepcopy(walk), anchor20=deepcopy(walk)),
    )


def test_motion_changes_pair_by_key_with_unchanged_total(motion_inputs):
    clips, original, runs = motion_inputs
    keys = [
        ("sprint1_subject4_rep0", "reference", "nominal", 0),
        ("sprint1_subject4_rep1", "reference", "sdk", 20),
        ("walk2_subject4_00", "official_stand", "sdk", 40),
        ("walk2_subject4_00", "reference", "nominal", 40),
    ]
    for arm, step in (("anchor18", 22000), ("anchor20", 22000), ("anchor20", 24000)):
        rows = runs[arm][step]["cases"]
        table = {compare_anchors.case_key(r): r for r in rows}
        for i, key in enumerate(keys):
            ok = bool(i % 2) != (arm == "anchor20" and step == 22000)
            table[key].update(
                completed=ok,
                survival_s=10 if ok else 1.72 + i,
                first_failure=None if ok else dict(reasons=["ee_body_pos", "foot_pos_xyz"]),
            )
    runs["anchor20"][22000]["cases"].reverse()
    data = compare_anchors.motion_changes(clips, original, runs)
    paired = data["matched_label_effect"][22000]
    for group in ("walk", "walk40", "sprint"):
        row = paired["groups"][group]
        assert row["before"] == row["after"] and row["gained"] == row["lost"] == 1
    indexes = [data["case_keys"].index(k) for k in keys]
    assert paired["groups"]["sprint_rep0"]["gained_ids"] == indexes[:1]
    assert paired["groups"]["sprint_rep1"]["lost_ids"] == indexes[1:2]
    assert paired["groups"]["walk40"]["gained_ids"] == indexes[2:3]
    assert paired["groups"]["walk"]["lost_ids"] == indexes[3:]
    assert data["late_progress"]["anchor20"]["groups"]["sprint"]["lost_ids"] == indexes[:1]
    for i, idx in enumerate(indexes):
        failed = paired["candidate" if i % 2 else "baseline"]
        assert data["failures"][failed][idx] == dict(survival_s=1.72 + i, reasons=["ee_body_pos", "foot_pos_xyz"])


@pytest.mark.parametrize("corrupt", ["missing", "duplicate", "test", "library", "reasons", "status", "time"])
def test_motion_changes_reject_corrupt_panels(motion_inputs, corrupt):
    detail = motion_inputs[-1]["anchor18"][24000]
    rows = detail["cases"]
    row = next(r for r in rows if r["clip"].startswith("sprint") and not r["completed"])
    if corrupt == "missing":
        rows.remove(row)
    elif corrupt == "duplicate":
        rows.append(row)
    elif corrupt == "test":
        detail["independent_test_used"] = True
    elif corrupt == "library":
        detail["library_sha256"] = "other"
    elif corrupt == "reasons":
        row["first_failure"]["reasons"] = []
    elif corrupt == "status":
        row["completed"] = True
    else:
        row["survival_s"] = 1.731
    with pytest.raises(ValueError, match="SDK|validation reports"):
        compare_anchors.motion_changes(*motion_inputs)
