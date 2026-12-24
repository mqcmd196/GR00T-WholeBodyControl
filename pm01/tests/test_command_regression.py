from copy import deepcopy

import pytest

from pm01 import command_regression as reg


def run_panel():
    return dict(
        entry_frames=150,
        seeds=reg.SEEDS,
        command_mps=2.2,
        cases=[
            dict(
                seed=s,
                damping=d,
                external_delay_ms=t,
                mode="floor20",
                added_buffer_ms=max(20 - t, 0),
                completed=True,
                survival_s=13.0,
                velocity_xy_m_s=[[1.0, 0]] * 300 + [[2.1, 0]] * 300 + [[0.0, 0]] * 50,
                p10_mps=2.1,
                median_mps=2.1,
                sustained=True,
            )
            for s, d, t in reg.STARTS
        ],
    )


def test_paired_delay_buffer_and_early_exit():
    report = run_panel()
    old = reg.running_results(report)
    for r in report["cases"][:2]:
        r.update(
            completed=False,
            survival_s=2.0,
            velocity_xy_m_s=[[0, 0]] * 100,
            median_mps=None,
            p10_mps=None,
            sustained=False,
        )
    delta = reg.compare(old, reg.running_results(report))
    assert delta["passed"] == dict(trials=12, baseline=12, candidate=10, gained=0, lost=2)
    assert delta["distinct_effective_conditions"]["passed"]["lost"] == 1
    assert delta["by_external_delay_ms"]["40"]["passed"]["lost"] == 0


@pytest.mark.parametrize("problem", ["duplicate", "miscount", "measurement", "delay", "short", "timing"])
def test_reject_bad_run_panel(problem):
    report = run_panel()
    r = report["cases"][0]
    if problem == "duplicate":
        report["cases"][-1] = r
    elif problem == "miscount":
        report["cases"].pop()
    elif problem == "measurement":
        r["velocity_xy_m_s"][300:600] = [[0, 0]] * 300
    elif problem == "delay":
        r["added_buffer_ms"] = 0
    elif problem == "timing":
        r["velocity_xy_m_s"].pop()
    else:
        report["entry_frames"] = 120
    with pytest.raises(ValueError):
        reg.running_results(report)


def test_stop_and_command_success_are_separate(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    ticks = 0
    row = dict(requested_frames=1300, received_frames=1300, completed=True, survival_s=26, segments=[])
    for (duration, gait, face), xy in zip(
        reg.WALK, [(0, 0), (0.31, 0), (0, 0.31), (-0.31, 0), (0, -0.31), (0, 0)], strict=True
    ):
        row["segments"].append(
            dict(
                start=ticks,
                end=ticks + duration,
                gait=gait,
                facing_deg=face,
                finished=True,
                facing_error_deg=0,
                accepted=True,
                body_velocity_mps=xy,
            )
        )
        ticks += duration
    assert reg.walk_result(row)["passed"]
    row["segments"][2]["accepted"] = False
    assert reg.walk_result(row)["stopped"] and not reg.walk_result(row)["passed"]
    row["segments"][-1]["body_velocity_mps"] = (0.19, 0)
    assert not reg.walk_result(row)["stopped"]
    early = deepcopy(row)
    early.update(completed=False, received_frames=331, survival_s=6.62, segments=row["segments"][:2])
    early["segments"][-1].update(finished=False, end=1300)
    assert not reg.walk_result(early)["reached_stop"]
    early["segments"].pop()
    with pytest.raises(ValueError):
        reg.walk_result(early)
