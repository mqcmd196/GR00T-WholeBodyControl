import copy
import json

import pytest

from pm01 import input_regression as reg


def trial(n=3):
    return dict(
        clip="walk",
        subject="actor",
        damping="sdk",
        delay_ms=0,
        duration_s=n / 50,
        survival_s=n / 50,
        completed=True,
        first_failure=None,
        ankle_squared_error_m2=[[0.01, 0.01]] * n,
        distal_arm_squared_error_m2=[0.04] * n,
    )


def test_prefix_uses_matching_frames_only():
    a = trial()
    b = trial()
    a["ankle_squared_error_m2"][-1] = [1000, 1000]
    a["distal_arm_squared_error_m2"][-1] = 1000
    b.update(
        completed=False,
        first_failure={"reasons": ["foot_pos_xyz"]},
        survival_s=0.04,
        ankle_squared_error_m2=[[0, 0.02], [0.02, 0]],
        distal_arm_squared_error_m2=[0.01, 0.01],
    )
    reg.measurement(a, False)
    reg.measurement(b, False)
    result = reg.compare({"a": a}, {"a": b})
    assert result["lost"] == 1 and result["gained"] == 0
    assert result["matched_frames"] == 2
    assert result["arm_rmse_cm"] == pytest.approx([20, 10])
    assert result["ankle_rmse_cm"] == pytest.approx([10, 10])
    b["subject"] = "different"
    with pytest.raises(ValueError, match="references"):
        reg.compare({"a": a}, {"a": b})


@pytest.mark.parametrize("n,expected", [(1, (0, 0, 0)), (43, (25, 0, 0)), (70, (48, 4, 0)), (110, (69, 22, 1))])
def test_dropout_counts_use_measured_frames(n, expected):
    row = trial(n)
    row["one_ankle_frames"], row["both_ankles_missing_frames"], row["frames_after_reconnection"] = expected
    reg.measurement(row, True)
    row["frames_after_reconnection"] += 1
    with pytest.raises(ValueError, match="outage"):
        reg.measurement(row, True)


def test_bad_measurements():
    row = trial()
    row["ankle_squared_error_m2"][0] = [-1, 0]
    with pytest.raises(ValueError, match="ankle"):
        reg.measurement(row, False)
    row = trial()
    row["distal_arm_squared_error_m2"][1] = float("nan")
    with pytest.raises(ValueError, match="arm"):
        reg.measurement(row, False)
    with pytest.raises(ValueError, match="Premature"):
        reg.measurement(dict(trial(), duration_s=1), False)


def make_panel(mode):
    rows = [dict(trial(), damping=gain, delay_ms=t) for gain in ("sdk", "nominal") for t in (0, 20, 40)]
    report = dict(
        cases=rows,
        summary=dict(completed=6, conditions=6, mean_s=0.06),
        split="development",
        plan_sha256="plan",
        independent_test_used=False,
        measure_ankles=True,
        missing_recordings=[],
        policy_sha256="student",
        input_weights_sha256=reg.INPUTS[mode],
        smpl_forecast=False,
        input=reg.INPUTS[mode],
        ankle_dropout=False,
        buffer_ms=60,
    )
    if mode == "pico":
        report.update(pico_adaptive=True, pico_forecast_sha256="pred")
    if mode == "reconnect":
        report.update(alternating_ankle_reconnect=True)
        for row in rows:
            row.update(one_ankle_frames=0, both_ankles_missing_frames=0, frames_after_reconnection=0)
    return report


def test_protocol_and_matching():
    report = make_panel("three")
    assert len(reg.index(report, "three", {"walk": "actor"}, "plan")) == 6
    for field, value in [
        ("independent_test_used", True),
        ("buffer_ms", 180),
        ("split", "confirmation"),
        ("diagnostic_recorded_channels", "full"),
        ("ankle_support_memory", "g1-sole-v1"),
        ("plan_sha256", "other"),
    ]:
        with pytest.raises(ValueError, match="protocol"):
            reg.index(dict(report, **{field: value}), "three", {"walk": "actor"}, "plan")
    report["cases"][0] = copy.deepcopy(report["cases"][1])
    with pytest.raises(ValueError, match="duplicate"):
        reg.index(report, "three", {"walk": "actor"}, "plan")


def test_matching_two_saved_directories(tmp_path, monkeypatch):
    fixed = dict(development=["walk"], library="data", smpl={"walk": "recording"})
    monkeypatch.setattr(reg, "split", lambda: (fixed, {"walk": dict(subject="actor")}))
    left, right = tmp_path / "before", tmp_path / "after"
    for folder in (left, right):
        folder.mkdir()
        (folder / "plan.json").write_text(json.dumps(fixed))
        for mode in reg.MODES:
            report = make_panel(mode)
            report["plan_sha256"] = reg.digest(folder / "plan.json")
            report["policy_sha256"] = folder.name
            (folder / (mode + ".json")).write_text(json.dumps(report))
    result = reg.paired(left, right)
    assert result["modes"]["pico"]["completed"] == [6, 6]
    assert result["modes"]["three"]["by_delay_ms"]["40"]["conditions"] == 2
    assert result["modes"]["five"]["by_clip"]["walk"]["subject"] == "actor"
    assert result["modes"]["five"]["by_clip"]["walk"]["matched_frames"] == 18
    path = right / "three.json"
    path.write_text(json.dumps(dict(reg.read(path), input_weights_sha256="different")))
    with pytest.raises(ValueError, match="tracker weights"):
        reg.paired(left, right)


def test_fixed_validation_panel():
    plan, selected = reg.split()
    assert len(selected) == len(plan["smpl"]) == 15
    assert len(plan["subjects"]) == 13
    assert all(r["split"] == "validation" for r in selected.values())
