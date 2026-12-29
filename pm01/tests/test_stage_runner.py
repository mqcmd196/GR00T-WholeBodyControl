"""Exercise actual child-process boundaries with fake runners and a private fake Slurm PATH."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from pm01 import pipeline, slurm_stage


def executable(path, source):
    path.write_text("#!/usr/bin/env python3\n" + source)
    path.chmod(0o755)
    return path


@pytest.fixture
def run(tmp_path, monkeypatch):
    # Even a test mistake cannot resolve system Slurm binaries through this PATH.
    (tmp_path / "python3").symlink_to(sys.executable)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    work = tmp_path / "a directory; with spaces"
    runner = executable(
        tmp_path / "runner with spaces",
        """import json, os, sys
from pathlib import Path
root = Path(os.environ['PM01_PIPELINE_WORK'])
with (root/'seen').open('a') as log:
    print(json.dumps([sys.argv[1:], os.getenv('PM01_KEEP_EVERY'), os.getenv('PM01_STAGE_RECONNECT')]), file=log)
raise SystemExit(int(os.getenv('FAKE_STATUS','0')))
""",
    )

    def launch(*opts, first=False):
        args = [sys.executable, "-B", "-m", "pm01.pipeline", "--work", str(work)]
        if first:
            args += [
                "--bones",
                str(tmp_path),
                "--lafan",
                str(work / "a; b.zip"),
                "--smpl-dir",
                str(tmp_path),
                "--no-wandb",
            ]
        return subprocess.run([*args, *opts], cwd=pipeline.PACKAGE.parent, capture_output=True, text=True)

    return work, runner, launch


def test_runner_path_hash_failure_and_reconnect(run, monkeypatch):
    work, runner, launch = run
    monkeypatch.setenv("FAKE_STATUS", "37")
    assert launch("--stage-runner", str(runner), first=True).returncode == 37
    assert not (work / "receipts/prepare.json").exists()
    opts = pipeline.read(work / "pipeline.json")["options"]
    assert opts["stage_runner"] == str(runner) and opts["stage_runner_sha256"] == pipeline.digest(runner)
    # A stage marker alone cannot bypass a missing or failed process exit.
    (work / "direct/assets").mkdir(parents=True)
    (work / "direct/assets/sdk_drive.json").write_text("{}")
    (work / "direct/prepared.json").write_text("{}")
    assert launch().returncode == 37
    assert "sdk-only" in launch("--sdk-only").stderr
    assert "differ" in launch("--stage-runner", str(runner.with_name("other"))).stderr
    runner.write_text(runner.read_text() + "\n# edited")
    assert "Changed stage runner" in launch().stderr
    first, second = [json.loads(line) for line in (work / "seen").read_text().splitlines()]
    assert first[0] == second[0] and first[2] == "0" and second[2] == "1"
    assert first[0][:5] == ["prepare", sys.executable, "-u", "-m", "pm01"]
    assert first[0][first[0].index("--lafan") + 1] == str(work / "a; b.zip")


def test_refuse_unusable_runner_before_start(run):
    work, runner, launch = run
    assert "absolute executable" in launch("--stage-runner", "relative", first=True).stderr
    runner.chmod(0o644)
    assert "absolute executable" in launch("--stage-runner", str(runner), first=True).stderr
    assert not (work / "pipeline.json").exists()


def test_runner_only_for_heavy_commands(run, monkeypatch):
    work, runner, _ = run
    work.mkdir()
    pipe = pipeline.Pipeline(
        work, dict(**pipeline.DEFAULTS, stage_runner=str(runner), stage_runner_sha256=pipeline.digest(runner))
    )
    (work / "student").mkdir()
    (work / "student/recipe.json").write_text('{"group":"fixed"}')
    for step in (12000, 24000, 36000):
        pipe.train(f"teacher-{step}", "teacher", until=step)
    for stage in ("distill", "finetune", "evaluate"):
        pipe.train(stage, stage)
    actual = [json.loads(line) for line in (work / "seen").read_text().splitlines()]
    assert [(argv[0], keep) for argv, keep, _ in actual] == [
        ("teacher-12000", "4000"),
        ("teacher-24000", "2000"),
        ("teacher-36000", "2000"),
        ("distill", "400"),
        ("finetune", None),
        ("evaluate", None),
    ]
    assert all(argv[argv.index("--workers") + 1] == "2" for argv, _, _ in actual)
    assert not pipe.active.exists()
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: calls.append(argv))
    for module in ("pm01.teacher_validation", "pm01.select_teacher", "pm01.arm_bundle"):
        pipe.command("local", module, [])
        assert calls[-1] == [sys.executable, "-u", "-m", module]
    runner.write_text("#!/bin/false\n")
    with pytest.raises(ValueError, match="Changed stage runner"):
        pipe.train("distill", "distill")


@pytest.fixture
def cluster(run, tmp_path, monkeypatch):
    work, _, _ = run
    work.mkdir()
    monkeypatch.setenv("PM01_PIPELINE_WORK", str(work))
    fake = """import json, os, sys
from pathlib import Path
base = Path(os.environ['PM01_PIPELINE_WORK'])
prog = Path(sys.argv[0]).name
args = sys.argv[1:]
with (base/'calls').open('a') as log:
    print(json.dumps([prog, *args]), file=log)
job = json.loads((base/'slurm/teacher-12000.json').read_text())
if prog == 'sbatch':
    assert 'id' not in job and not job['released']
    print('54321;cluster')
elif prog == 'scontrol':
    assert job['id'] == '54321'
    if args[0] == 'show':
        if os.getenv('PURGED'): raise SystemExit(1)
        print('JobId=54321 JobName=' + job['name'], 'JobState=PENDING Reason=JobHeldUser',
              'TimeLimit=10:00:00 Requeue=0 TresPerJob=gres/gpu:nvidia_gb200:1')
    elif args == ['release','54321']:
        assert job['release_requested']
    else:
        raise RuntimeError(args)
elif prog == 'sacct':
    assert job['released'] or (os.getenv('PURGED') and job['release_requested'])
    if os.getenv('FAKE_SACCT_ONCE') and not (base/'outage').exists():
        (base/'outage').touch()
        print(os.environ['FAKE_SACCT_ONCE'], file=sys.stderr)
        raise SystemExit(1)
    print('54321|' + job['name'] + '|' + os.getenv('FAKE_STATE','COMPLETED|0:0') + '|45')
"""
    for cmd in ("sbatch", "scontrol", "sacct"):
        executable(tmp_path / cmd, fake)

    def invoke():
        return subprocess.run(
            [str(pipeline.PACKAGE / "slurm_stage.py"), "teacher-12000", sys.executable, "-m", "pm01", "a ; b"],
            text=True,
            capture_output=True,
        )

    return work, invoke


@pytest.mark.parametrize(("state", "code"), [("COMPLETED|0:0", 0), ("FAILED|17:0", 17), ("CANCELLED by 1|0:0", 1)])
def test_hold_record_release_and_reuse_terminal(cluster, monkeypatch, state, code):
    work, invoke = cluster
    monkeypatch.setenv("FAKE_STATE", state)
    first = invoke()
    assert first.returncode == code, first.stderr
    assert invoke().returncode == code
    calls = [json.loads(line) for line in (work / "calls").read_text().splitlines()]
    assert [a[0] for a in calls] == ["sbatch", "scontrol", "scontrol", "sacct"]
    assert {"--hold", "--no-requeue", "--time=10:00:00", "--gpus=nvidia_gb200:1", "--cpus-per-task=32"} <= set(
        calls[0]
    )
    assert calls[0][-5:] == ["--execute", sys.executable, "-m", "pm01", "a ; b"]
    assert calls[2] == ["scontrol", "release", "54321"]
    assert pipeline.read(work / "slurm/teacher-12000.json")["elapsed_seconds"] == 45


def test_lost_accounting_reconnects_without_resubmission(cluster, monkeypatch):
    work, invoke = cluster
    monkeypatch.setenv("FAKE_STATE", "UNCONFIRMED|0:0")
    assert invoke().returncode
    monkeypatch.delenv("FAKE_STATE")
    monkeypatch.setenv("PM01_STAGE_RECONNECT", "1")
    assert invoke().returncode == 0
    calls = [json.loads(line)[0] for line in (work / "calls").read_text().splitlines()]
    assert calls == ["sbatch", "scontrol", "scontrol", "sacct", "sacct"]


def test_no_resubmission_on_ambiguous_job(cluster, monkeypatch):
    work, invoke = cluster
    monkeypatch.setenv("PM01_STAGE_RECONNECT", "1")
    assert "Refusing to resubmit" in invoke().stderr
    (work / "slurm/teacher-12000.json").write_text('{"released":false}')
    assert "Unconfirmed submission" in invoke().stderr
    assert not (work / "calls").exists()


def test_spooled_script_runs_one_argv_directly(run, monkeypatch):
    monkeypatch.setenv("PM01_KEEP_EVERY", "2000")
    p = subprocess.run(
        [
            str(pipeline.PACKAGE / "slurm_stage.py"),
            "--execute",
            sys.executable,
            "-c",
            "import os, sys; print(os.environ['PM01_KEEP_EVERY'], sys.argv[1]); sys.exit(23)",
            "one argument; $HOME",
        ],
        text=True,
        capture_output=True,
    )
    assert p.returncode == 23
    assert p.stdout.strip() == "2000 one argument; $HOME"


def test_driver_rejoins_an_existing_runner_without_another_submission(cluster, monkeypatch):
    work, invoke = cluster
    assert invoke().returncode == 0
    before = (work / "calls").read_text()
    monkeypatch.setenv("PM01_STAGE_RECONNECT", "1")
    with ThreadPoolExecutor(1) as pool:
        with (work / "slurm/.lock").open("a") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            waiting = pool.submit(invoke)
            time.sleep(0.25)
            assert not waiting.done()
        assert waiting.result(timeout=5).returncode == 0
    assert before == (work / "calls").read_text()


def test_reconnect_after_release_survives_purged_controller_record(cluster, monkeypatch):
    work, invoke = cluster
    assert invoke().returncode == 0
    path = work / "slurm/teacher-12000.json"
    data = pipeline.read(path)
    data["released"] = False
    data.pop("returncode")
    path.write_text(json.dumps(data))
    monkeypatch.setenv("PM01_STAGE_RECONNECT", "1")
    monkeypatch.setenv("PURGED", "1")
    assert invoke().returncode == 0
    calls = [json.loads(line)[0] for line in (work / "calls").read_text().splitlines()]
    assert calls == ["sbatch", "scontrol", "scontrol", "sacct", "scontrol", "sacct"]


@pytest.mark.parametrize(
    "diagnostic",
    [
        "sacct: error: _fetch_child: failed to fetch remote configs: "
        "Unable to contact slurm controller (connect failure)",
        "sacct: error: _establish_config_source: failed to fetch config",
        "sacct: fatal: Could not establish a configuration source",
    ],
)
def test_sacct_outage_only_retries_the_recorded_query(cluster, monkeypatch, diagnostic):
    work, _ = cluster
    path = work / "slurm/teacher-12000.json"
    path.parent.mkdir()
    monkeypatch.setenv("FAKE_SACCT_ONCE", diagnostic)
    sleeps = []
    monkeypatch.setattr(slurm_stage, "time", SimpleNamespace(sleep=sleeps.append))
    assert slurm_stage.run(path, "teacher-12000", [sys.executable, "-m", "pm01"]) == 0
    calls = [json.loads(line) for line in (work / "calls").read_text().splitlines()]
    assert [c[0] for c in calls] == ["sbatch", "scontrol", "scontrol", "sacct", "sacct"]
    assert calls[2] == ["scontrol", "release", "54321"]
    assert calls[-2] == calls[-1] and calls[-1][2:4] == ["-j", "54321"]
    assert sleeps == [slurm_stage.SACCT_BACKOFF_SECONDS[0]]
    assert pipeline.read(path)["state"] == "COMPLETED"


@pytest.mark.parametrize("timeout", [True, False])
def test_sacct_exhaustion_keeps_the_job_for_reconnection(tmp_path, monkeypatch, timeout):
    path = tmp_path / "job.json"
    job = dict(id="54321", name="same", released=True)
    slurm_stage.save(path, job)
    calls, sleeps = [], []

    def outage(*query, **kwargs):
        calls.append(query)
        if timeout:
            raise subprocess.TimeoutExpired(query, 120)
        raise subprocess.CalledProcessError(1, query, stderr="unable to contact slurm controller")

    monkeypatch.setattr(slurm_stage, "command", outage)
    monkeypatch.setattr(slurm_stage, "time", SimpleNamespace(sleep=sleeps.append))
    with pytest.raises(subprocess.TimeoutExpired if timeout else subprocess.CalledProcessError):
        slurm_stage.wait(path, job)
    assert tuple(sleeps) == slurm_stage.SACCT_BACKOFF_SECONDS
    assert len(calls) == len(sleeps) + 1 and len(set(calls)) == 1
    assert calls[0][:4] == ("sacct", "-nPX", "-j", "54321")
    assert pipeline.read(path) == job and "returncode" not in job


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("54322|same|COMPLETED|0:0|1", "identity mismatch"),
        ("54321|different|COMPLETED|0:0|1", "identity mismatch"),
        ("54321|same|UNKNOWN|0:0|1", "UNKNOWN"),
        ("54321|same|RUNNING|0:0|1", "Unconfirmed release"),
        ("54321|same|COMPLETED|0:0|1\n54321|same|FAILED|1:0|1", "ambiguous"),
    ],
)
def test_timeout_does_not_bypass_accounting_or_release_checks(tmp_path, monkeypatch, row, message):
    sleeps = []

    def recover(*query, **kwargs):
        if not sleeps:
            raise subprocess.TimeoutExpired(query, 120)
        return row

    monkeypatch.setattr(slurm_stage, "command", recover)
    monkeypatch.setattr(slurm_stage, "time", SimpleNamespace(sleep=sleeps.append))
    path = tmp_path / "job.json"
    with pytest.raises(RuntimeError, match=message):
        slurm_stage.wait(path, dict(id="54321", name="same"), terminal_only=True)
    assert len(sleeps) == 1 and not path.exists()


def test_permanent_sacct_error_is_not_retried(monkeypatch):
    def invalid(*query, **kwargs):
        raise subprocess.CalledProcessError(1, query, stderr="sacct: invalid option")

    monkeypatch.setattr(slurm_stage, "command", invalid)
    monkeypatch.setattr(slurm_stage, "time", SimpleNamespace(sleep=lambda _: pytest.fail("unexpected retry")))
    with pytest.raises(subprocess.CalledProcessError):
        slurm_stage.accounting_row("54321")
