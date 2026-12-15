"""Receipt checks use no unpickling, training, simulator or live W&B service."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pm01.verify_recipe import check_arm, check_split, panel, readback, selection, verify


def put(root, name, value):
    path = root / name
    path.parent.mkdir(exist_ok=True, parents=True)
    data = value if isinstance(value, bytes) else json.dumps(value).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def cases():
    return [
        dict(clip="step", start="reference", damping=d, delay_ms=t, completed=False, survival_s=1.5)
        for d in ("nominal", "sdk")
        for t in (0, 20, 40)
    ]


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.sources import G1_REV, G1_SHA

    updates = dict(teacher=2, distill=2, finetune=2)
    put(
        tmp_path,
        "recipe.json",
        dict(
            group="g", settings=dict(backend="sdk", profile="smoke", updates=updates, num_envs=2, g1_sha256=G1_SHA)
        ),
    )
    put(tmp_path, "assets/sources.json", dict(g1=G1_REV, checkpoint_sha256=G1_SHA))
    files = ("data/train.pkl", "data/validation.pkl", "data/manifest.json", "assets/g1_policy.pt")
    records = [dict(key="t", split="train", subject="a"), dict(key="step", split="validation", subject="b")]
    put(
        tmp_path,
        "prepared.json",
        {f: put(tmp_path, f, dict(clips=records) if f.endswith(".json") else b"prepared") for f in files},
    )
    weights = {}
    for stage in updates:
        weights[stage] = put(tmp_path, stage + "/last.pt", stage.encode())
        put(tmp_path, stage + "/complete.json", dict(updates=2, rollout=24, backend="sdk", wandb_url=None))
        put(tmp_path, stage + "/progress.json", dict(updates=2, rollout_frames=96))
    results = {
        stage: dict(score=[0, 1.5], checkpoint_sha256=weights[stage], cases=cases())
        for stage in ("finetune", "distill")
    }
    save_results(
        tmp_path,
        dict(
            selected="distill",
            validation=results,
            independent_test_used=False,
            export_sha256=put(tmp_path, "evaluation/pm01.pt", b"export"),
        ),
    )
    return tmp_path


def save_results(root, report):
    sha = put(root, "evaluation/results.json", report)
    put(root, "evaluation/complete.json", dict(selected=report["selected"], results_sha256=sha, url=None))


def test_offline_check_is_read_only_and_keeps_first_student_on_ties(work):
    def snapshot():
        return {p: p.stat().st_mtime_ns for p in work.rglob("*")}

    before = snapshot()
    assert verify(work)["selected"] == "distill"
    assert snapshot() == before
    with pytest.raises(FileNotFoundError):
        verify(work, all_modes=True)
    with pytest.raises(ValueError, match="PICO"):
        verify(work, pico=True)


def test_reject_stale_selection_or_changed_export(work):
    marker = work / "evaluation/complete.json"
    original = json.loads(marker.read_text())
    put(work, "evaluation/complete.json", original | {"selected": "finetune"})
    with pytest.raises(ValueError, match="selection"):
        selection(work)
    put(work, "evaluation/complete.json", original)
    put(work, "evaluation/pm01.pt", b"replaced")
    with pytest.raises(ValueError, match="export"):
        selection(work)


@pytest.mark.parametrize("change", ("test", "missing", "score", "starts", "winner"))
def test_consistent_hashes_do_not_hide_bad_measurements(work, change):
    report = json.loads((work / "evaluation/results.json").read_text())
    row = report["validation"]["finetune"]
    if change == "test":
        report["independent_test_used"] = True
    elif change == "missing":
        row["cases"].pop()
    elif change == "score":
        row["score"][0] = 6
    elif change == "starts":
        for item in row["cases"]:
            item["start"] = "official_stand"
    else:
        report["selected"] = "finetune"
    save_results(work, report)
    with pytest.raises(ValueError):
        verify(work)


def test_panel_cannot_duplicate_one_delay_in_place_of_another():
    rows = cases()
    with pytest.raises(ValueError, match="duplicate"):
        panel(rows[:-1] + rows[:1], ("clip",))


def test_arm_manifest_must_cover_every_output_and_match_parent(work, tmp_path):
    out = tmp_path / "bundle"
    files = ["controller/last.pt", "controller/robot-reference.torchscript.pt"]
    manifest = dict(
        parent_sha256="a",
        source_adapters={},
        arm_height_gain=0.65,
        sha256={k: put(out, k, b"derived") for k in files},
    )
    put(out, "manifest.json", manifest)
    assert check_arm(work, out, "a", False)["files"] == 2
    with pytest.raises(ValueError, match="parent"):
        check_arm(work, out, "b", False)
    with pytest.raises(ValueError, match="adapters"):
        check_arm(work, out, "a", True)
    name = "modes/five-point-reference.pt"
    put(out, "manifest.json", manifest | {"motion_inputs": {name: put(work, name, b"reference")}})
    with pytest.raises(ValueError, match="arm input"):
        check_arm(work, out, "a", False)
    del manifest["sha256"][files[1]]
    put(out, "manifest.json", manifest)
    with pytest.raises(ValueError, match="file list"):
        check_arm(work, out, "a", False)


def test_readback_checks_artifact_group_and_distinct_run_ids(work):
    path = work / "evaluation/results.json"

    def download(root, replace):
        target = Path(root) / path.name
        target.write_bytes(path.read_bytes())
        return target.open("rb")

    run = SimpleNamespace(
        group="g", state="finished", summary={"update": 2}, file=lambda name: SimpleNamespace(download=download)
    )
    api = SimpleNamespace(run=lambda key: run)
    url = "https://wandb.ai/entity/project/runs/abc"
    receipts = {"evaluation": (path.parent, [path.name])}
    assert len(readback(api, "g", {"evaluation": url}, receipts, {})) == 1
    with pytest.raises(ValueError, match="Duplicate"):
        readback(api, "g", {"a": url, "b": url}, {}, {})
    with pytest.raises(ValueError, match="update count"):
        readback(api, "g", {"teacher": url}, {}, {"teacher": 3})
    run.group = None
    assert len(readback(api, "g", {"headset-reference": url}, {}, {})) == 1
    with pytest.raises(ValueError, match="group"):
        readback(api, "g", {"evaluation": url}, receipts, {})


def test_missing_entire_clip_or_training_person_leak():
    records = [dict(key="t", split="train", subject="a"), dict(key="step", split="validation", subject="b")]
    with pytest.raises(ValueError, match="coverage"):
        check_split(records + [dict(key="other", split="validation", subject="b")], cases())
    with pytest.raises(ValueError, match="overlap"):
        check_split([records[0], records[1] | {"subject": "a"}], cases())
