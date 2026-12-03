import numpy as np
import pytest


def test_velocity_and_stationary_excursion_use_the_final_two_seconds():
    from pm01.run_command_series import segment_scores

    cmds = np.array([[5, 2.2, 0], [5, 0, 0]])
    xy = np.column_stack([np.r_[np.arange(251) * 2.2 / 50, np.full(250, 11)], np.zeros(501)])
    rows = segment_scores(xy, 0, cmds)
    assert all(r["passed"] for r in rows)
    assert rows[-1]["excursion_m"] == 0
    assert not segment_scores(xy[:-1], 0, cmds)[-1]["passed"]
    xy[-50:, 1] = 0.21
    assert not segment_scores(xy, 0, cmds)[-1]["passed"]


def test_command_cannot_see_new_heading_before_its_arrival(monkeypatch):
    from pm01.evaluate import SDKWalk
    from pm01.run_command_series import CommandedSDK

    def inspect(self, d, ref, t, previous, hist):
        return ref["label"], t

    monkeypatch.setattr(SDKWalk, "observations", inspect)
    sdk = object.__new__(CommandedSDK)
    sdk.forecasts = [dict(label=v, future=np.arange(500)) for v in ("straight", "turn")]
    sdk.starts = np.array([0, 200])
    sdk.reference_lead = 1
    assert sdk.observations(None, None, 199, None, None) == ("straight", 200)
    assert sdk.observations(None, None, 200, None, None) == ("turn", 201)


def test_command_validation_rejects_unsupported_velocity_or_short_window():
    from pm01.run_command_series import validate

    assert validate([(5, 2.2, 0), (5, 1.4, 20)]).shape == (2, 3)
    for commands in ([(5, 2.2, 0), (5, 4, 0)], [(6, 2.2, 0), (3, 0, 0)]):
        with pytest.raises(ValueError):
            validate(commands)


def test_fresh_recipe_scores_new_course_with_its_own_training_slowdown(tmp_path, monkeypatch):
    from pathlib import Path
    import subprocess

    from pm01.paths import digest, read, write
    from pm01.run_course import prepare_command_calibration

    policy, reference, course = [tmp_path / name for name in ("policy.pt", "run.npz", "course.json")]
    for path in (policy, reference, course):
        path.write_bytes(path.name.encode())
    signatures = dict(
        policy_sha256=digest(policy), reference_sha256=digest(reference), calibration_sha256=digest(course)
    )
    calls = []

    def execute(cmd, check, env):
        calls.append(cmd)
        assert env["PM01_WORK"] == str(tmp_path)
        output = Path(cmd[cmd.index("--output") + 1])
        if "--slowdown" in cmd:
            cases = [
                dict(
                    command_mps=1.4,
                    command_deg=0,
                    bias_deg=0,
                    damping=d,
                    effective_ms=max(20, ms),
                    after=dict(heading_deg=11),
                    completed=True,
                )
                for d in ("nominal", "sdk")
                for ms in (0, 20, 40)
            ]
            write(output, dict(cases=cases, **signatures))
        else:
            assert "--slowdown-calibration" in cmd and cmd.count("--command") == 6
            write(output, dict(cases=[dict(passed=True)] * 6))

    monkeypatch.setattr(subprocess, "run", execute)
    prepare_command_calibration(tmp_path, policy, reference, course)
    prepare_command_calibration(tmp_path, policy, reference, course)
    assert len(calls) == 2 and read(next(tmp_path.glob("command-audit-*/decision.json")))["accepted"]
