import json
import sys

import pytest

from pm01 import compare_anchors, retention_trial
from pm01.pipeline import read
from pm01.retention_exposure import audit_exposure
from pm01.tests.test_compare_retention import restarts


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


def test_anchor_cli_and_wrong_label_source(tmp_path, monkeypatch):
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
    with pytest.raises(FileExistsError):
        compare_anchors.main()
    corrupt = tmp_path / "anchor20/retention-23200.json"
    corrupt.write_text(json.dumps(dict(read(corrupt), anchor="mismatch")))
    with pytest.raises(ValueError, match="Wrong action source"):
        compare_anchors.main()
