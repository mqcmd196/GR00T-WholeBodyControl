"""Run the bundled Slurm path in a miniature checkout without any real scheduler or training."""

import hashlib
import shutil
import subprocess
import sys
import zipfile

import pytest

from pm01 import pipeline


def script(path, body):
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(0o755)


@pytest.fixture
def tiny(tmp_path):
    repo, work = tmp_path / "repo", tmp_path / "work"
    pkg = repo / "pm01"
    (repo / ".git").mkdir(parents=True)
    (pkg / "config").mkdir(parents=True)
    (repo / "gear_sonic").mkdir()
    (repo / "gear_sonic/__init__.py").touch()
    for f in [
        "__init__",
        "pipeline",
        "slurm_stage",
        "verify_teacher_segment",
        "verify_recipe",
        "teacher_segments",
    ]:
        shutil.copy2(pipeline.PACKAGE / f"{f}.py", pkg / f"{f}.py")
    for f in ["teacher_validation.py", "distill.py", "learning.py", "config/training.yaml", "config/student.yaml"]:
        (pkg / f).write_text("")
    (repo / "gear_sonic/dynamics.py").write_text("mode = 'original'\n")
    (pkg / "__main__.py").write_text("""import hashlib,json,sys
from pathlib import Path
from gear_sonic.dynamics import mode
assert mode == 'original'
assert sys.argv[sys.argv.index('--workers')+1] == '32'
out = Path(sys.argv[sys.argv.index('--work')+1])
files = ['data/manifest.json','data/train.pkl','data/validation.pkl','assets/g1_policy.pt']
prepared = {}
for f in [*files,'recipe.json','assets/sdk_drive.json']:
    p = out/f
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text('{}')
    if f in files:
        prepared[f]=hashlib.sha256(p.read_bytes()).hexdigest()
(out/'prepared.json').write_text(json.dumps(prepared))
""")
    (tmp_path / "person.pkl").write_bytes(b"smpl")
    (tmp_path / "motion.csv").write_bytes(b"bones")
    (tmp_path / "sdk.xml").write_bytes(b"sdk")
    (pkg / "config/sdk-blobs.json").write_text('{"sdk.xml":"reference"}')
    (pkg / "config/motions.tsv").write_text(
        f"key\tsplit\tsource\tsha256\nperson\ttrain\tmotion.csv\t{hashlib.sha256(b'bones').hexdigest()}\n"
    )
    tools = tmp_path / "fake-bin"
    tools.mkdir()
    (tools / "python3").symlink_to(sys.executable)
    script(
        tools / "git",
        """from pathlib import Path
import sys
root=Path(sys.argv[2])
assert sys.argv[3]=='ls-files'
for f in root.rglob('*'):
    if f.is_file():
        print(str(f.relative_to(root)),end='\\x00')
""",
    )
    for tool in ("sbatch", "scontrol", "sacct"):
        script(
            tools / tool,
            """import json, os, subprocess, sys
from pathlib import Path
stage = Path(os.environ['PM01_PIPELINE_WORK']) / 'slurm'
program = Path(sys.argv[0]).name
job = json.loads((stage/'prepare.json').read_text())
args = sys.argv[1:]
if program=='sbatch':
    assert not (stage/'submitted').exists()
    (stage/'submitted').write_text(json.dumps(args[args.index('--execute')-1:]))
    print('43210')
elif program=='scontrol':
    if args[0]=='show':
        print('JobId=43210 JobName='+job['name'], 'JobState=PENDING Reason=JobHeldUser',
              'TimeLimit=10:00:00 Requeue=0 TresPerJob=gres/gpu:nvidia_gb200:1')
    else:
        assert args == ['release','43210']
        payload = json.loads((stage/'submitted').read_text())
        result = subprocess.run(payload)
        (stage/'exit').write_text(str(result.returncode))
else:
    rc=(stage/'exit').read_text()
    state='COMPLETED' if rc=='0' else 'FAILED'
    print('43210|'+job['name']+'|'+state+'|'+rc+':0|3')
""",
        )

    with zipfile.ZipFile(tmp_path / "archive.zip", "w") as archive:
        archive.writestr("source.bvh", b"sample")

    def start(first=False, plan_only=False):
        command = [sys.executable, "-B", "-m", "pm01.pipeline", "--work", str(work), "--through", "prepare"]
        if plan_only:
            command.append("--plan-only")
        if first:
            command += [
                "--stage-runner",
                str(pkg / "slurm_stage.py"),
                "--no-wandb",
                "--bones",
                "..",
                "--smpl-dir",
                "..",
                "--sdk",
                "..",
                "--lafan",
                "../archive.zip",
            ]
        return subprocess.run(
            command,
            cwd=repo,
            capture_output=True,
            text=True,
            env=dict(PATH=str(tools), PYTHONPATH=str(repo), HOME=str(tmp_path), WANDB_MODE="disabled"),
        )

    initial = start(first=True, plan_only=True)
    assert initial.returncode == 0 and "No jobs submitted" in initial.stdout, initial.stderr
    assert not (work / "slurm").exists()
    return repo, work, start


def test_unresolved_lfs_mesh_stops_before_publishing_the_snapshot(tiny, tmp_path, monkeypatch):
    repo, work, _ = tiny
    mesh = repo / "gear_sonic/g1.STL"
    mesh.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 3000\n")
    monkeypatch.setenv("PATH", str(tmp_path / "fake-bin"))
    other = tmp_path / "second"
    with pytest.raises(ValueError, match=r"gear_sonic/g1.STL.*git lfs pull"):
        pipeline.freeze(repo, other, pipeline.read(work / "checkout/manifest.json")["paths"])
    assert not other.exists()
    assert not list(tmp_path.glob(".pm01-source-*"))


def test_resume_uses_frozen_checkout_for_the_driver_and_batch_job(tiny):
    repo, work, start = tiny
    copy = work / "checkout"
    assert pipeline.read(work / "pipeline.json")["options"]["stage_runner"] == str(copy / "pm01/slurm_stage.py")
    for rel in ("pm01/__main__.py", "gear_sonic/dynamics.py", "pm01/slurm_stage.py", "pm01/learning.py"):
        (repo / rel).write_text("raise RuntimeError('changed live file')")
    run = start()
    assert run.returncode == 0, run.stderr
    assert (work / "receipts/prepare.json").exists()
    assert not (work / "runner-active.json").exists()
    assert start().returncode == 0
    (copy / "gear_sonic/dynamics.py").write_text("changed")
    assert "Changed Slurm checkout" in start().stderr


def test_queue_detects_changed_physics_before_trainer(tiny, tmp_path):
    _, work, start = tiny
    (tmp_path / "sdk.xml").write_bytes(b"changed")
    assert start().returncode != 0
    assert "Changed shared pipeline inputs" in (work / "logs/prepare.log").read_text()
    assert not (work / "direct/prepared.json").exists()


def test_check_the_same_motion_and_smpl_inputs_before_modes(tiny, tmp_path):
    _, work, _ = tiny
    checkout = work / "checkout"
    pipeline.check_inputs(checkout, modes=True)
    (tmp_path / "person.pkl").unlink()
    with pytest.raises(ValueError, match="Changed shared"):
        pipeline.check_inputs(checkout, modes=True)
    (tmp_path / "person.pkl").write_bytes(b"smpl")
    (tmp_path / "motion.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed BONES"):
        pipeline.check_inputs(checkout, modes=True)


def test_plan_only_never_submits_on_resume(tiny, tmp_path):
    _, work, start = tiny
    plan = (work / "pipeline.json").read_bytes()
    assert start(plan_only=True).returncode == 0
    assert not (work / "slurm").exists()
    assert (work / "pipeline.json").read_bytes() == plan
    (tmp_path / "motion.csv").write_bytes(b"changed")
    assert "Changed BONES input" in start(plan_only=True).stderr
    assert not (work / "slurm").exists()


def test_bvh_preflight_checks_warmup_and_ignores_test(tmp_path):
    catalog = tmp_path / "motions.tsv"
    catalog.write_text(
        "split\tsource\tsha256\n"
        f"source\tsetup.bvh\t{hashlib.sha256(b'raw').hexdigest()}\n"
        "test\treserved.bvh\tignored\n"
    )
    path = tmp_path / "lafan.zip"
    for blob in (b"raw", b"corrupted"):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("setup.bvh", blob)
        if blob == b"raw":
            assert pipeline.check_lafan(path, catalog) == 1
        else:
            with pytest.raises(ValueError, match="Changed BVH"):
                pipeline.check_lafan(path, catalog)


def test_only_allocated_data_stages_use_the_full_cpu_reservation(tiny, monkeypatch):
    _, work, _ = tiny
    options = pipeline.read(work / "pipeline.json")["options"]
    assert options["workers"] == 2
    monkeypatch.setattr(pipeline, "PACKAGE", work / "checkout/pm01")
    pipe = pipeline.Pipeline(work, options)
    commands = {}
    monkeypatch.setattr(pipe, "command", lambda step, module, argv, **env: commands.update({step: argv}))
    pipe.train("prepare", "prepare")
    pipe.train("teacher-12000", "teacher", until=12000)
    for stage in ("distill", "finetune", "evaluate"):
        pipe.train(stage, stage)
    assert {k: v[v.index("--workers") + 1] for k, v in commands.items()} == {
        "prepare": "32",
        "teacher-12000": "2",
        "distill": "2",
        "finetune": "2",
        "evaluate": "32",
    }

    # A GPU command must not change the subsequent standalone SDK invocation.
    def sdk(step, module, argv, **env):
        assert module == "pm01.teacher_validation" and env == {"CUDA_VISIBLE_DEVICES": ""}
        assert argv[argv.index("--workers") + 1] == "2" and "--no-wandb" in argv
        raise InterruptedError("captured local SDK command")

    monkeypatch.setattr(pipe, "command", sdk)
    (pipe.student / "distill").mkdir(parents=True)
    (pipe.student / "prepared.json").write_text("{}")
    (pipe.student / "distill/update-8000.pt").touch()
    with pytest.raises(InterruptedError, match="captured local SDK command"):
        pipe.reports("distill", [8000])
