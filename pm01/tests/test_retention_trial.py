import os
from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest
import torch

from pm01 import retention_trial as trial


def save_checkpoint(path, step, weight=1):
    torch.save(
        dict(
            updates=step,
            policy={"weight": weight},
            critic={"bias": 1},
            optimizer={"state": 1},
            scheduler={"last_epoch": step},
        ),
        path,
    )


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    return build_pipeline(tmp_path, monkeypatch)


def build_pipeline(tmp_path, monkeypatch, *, clips=(), original=None):
    root = tmp_path / "pipeline"
    work = root / "direct"
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setenv("PM01_WORK", str(work))
    from pm01.paths import CONFIG, PACKAGE, digest, write

    sources = {key: digest(PACKAGE / key) for key in ("learning.py", "config/motions.tsv", "config/training.yaml")}
    write(
        root / "pipeline.json", dict(options=dict(teacher_target=48000, project="source"), source_sha256=sources)
    )
    settings = dict(
        profile="full",
        backend="isaac",
        updates=dict(teacher=48000),
        seed=15,
        num_envs=1024,
        motion_index=sources["config/motions.tsv"],
        training_config=sources["config/training.yaml"],
    )
    write(work / "recipe.json", dict(settings=settings, group="original"))
    prepared = {}
    for name in ("data/train.pkl", "data/validation.pkl", "data/manifest.json", "assets/g1_policy.pt"):
        write(work / name, {"clips": clips} if name == "data/manifest.json" else name)
        prepared[name] = digest(work / name)
    write(work / "prepared.json", prepared)
    write(work / "assets/sdk_drive.json", {})
    inputs = (*prepared, "recipe.json", "prepared.json", "assets/sdk_drive.json")
    files = {f"direct/{name}": digest(work / name) for name in inputs}
    write(root / "receipts/prepare.json", dict(files=files))
    teacher = work / "teacher"
    teacher.mkdir()
    cfg = OmegaConf.load(CONFIG / "training.yaml")
    cfg.algo.config.num_learning_iterations = 12000
    cfg.seed = 15
    cfg.use_wandb = False
    cfg.project_name = "source"
    cfg.wandb.wandb_group = "original"
    OmegaConf.save(cfg, teacher / "train.yaml")
    for end in (12000, 24000):
        files = {}
        for step in trial.teacher_steps(end):
            path = teacher / f"update-{step}.pt"
            save_checkpoint(path, step)
            report = root / f"reports/teacher/sdk-{step}.json"
            write(
                report,
                dict(
                    (original or {}).get(step, {}),
                    teacher_sha256=digest(path),
                    library_sha256=prepared["data/validation.pkl"],
                    independent_test_used=False,
                ),
            )
            files[str(path.relative_to(root))] = digest(path)
            files[str(report.relative_to(root))] = digest(report)
        marker = teacher / f"segment-{end}.json"
        write(marker, dict(updates=end, target=48000, checkpoint_sha256=digest(teacher / f"update-{end}.pt")))
        files[str(marker.relative_to(root))] = digest(marker)
        write(root / f"receipts/teacher-{end}.json", dict(files=files, audit=dict(updates=end, target=48000)))

    def launch(arm, prepare=True, out=None):
        arguments = [
            "trial",
            "--pipeline",
            str(root),
            "--parent",
            "18000",
            "--target",
            "24000",
            "--project",
            "paired",
            "--arm",
            arm,
            "--out",
            str(out or tmp_path / arm),
        ]
        monkeypatch.setattr(sys, "argv", arguments + (["--prepare-only"] if prepare else []))
        trial.main()

    return root, launch


def test_prepare_pair_and_launch_once(pipeline, tmp_path, monkeypatch):
    from pm01.paths import digest, read, write

    root, launch = pipeline
    parent = root / "direct/teacher/update-18000.pt"
    start = digest(parent)
    groups = set()
    for arm, weight in (("control", 0.0), ("delay", 0.1), ("walk", 0.1), ("walk_delay", 0.1), ("retain", 0.1)):
        launch(arm)
        out = tmp_path / arm
        plan = read(out / "continuation.json")
        groups.add(plan["group"])
        assert plan["inputs"]["arm"] == arm
        assert plan["inputs"]["retention_weight"] == weight
        assert plan["inputs"]["parent"] == start == digest(out / "last.pt") == digest(out / "initial.pt")
        assert not parent.samefile(out / "last.pt")
        cfg = OmegaConf.load(out / "train.yaml")
        assert cfg.wandb.wandb_group == plan["group"]
        assert cfg.algo.trl.num_total_batches == 6000
        assert cfg.trainer._target_ == "pm01.teacher_retention.RetentionTrainer"
        assert cfg.callbacks.checkpoint._target_ == "pm01.learning.StageCallback"
    assert len(groups) == 5
    monkeypatch.setenv("PM01_TEACHER_SEGMENT", "24000")

    def fake_run(command, *, cwd, env, check):
        assert command[-1] == "pm01.ppo" and check
        assert Path(env["PM01_STAGE_DIR"]) == out and Path(env["PM01_WORK"]) == root / "direct"
        assert env["PM01_GROUP"] == plan["group"] and env["PM01_PROJECT"] == "paired"
        assert "PM01_TEACHER_SEGMENT" not in env
        assert (env["PM01_SAVE_EVERY"], env["PM01_KEEP_EVERY"], env["PM01_TOTAL"]) == ("100", "2000", "24000")
        for step in (20000, 22000, 24000):
            save_checkpoint(out / f"update-{step}.pt", step)
        (out / "last.pt").write_bytes((out / "update-24000.pt").read_bytes())
        write(out / "complete.json", dict(updates=24000, wandb_url="url"))

    monkeypatch.setattr(trial.subprocess, "run", fake_run)
    launch("retain", prepare=False)
    complete = read(out / "complete.json")
    assert complete["checkpoint_sha256"] == digest(out / "last.pt")
    assert complete["continuation_sha256"] == digest(out / "continuation.json")
    assert complete["checkpoints_sha256"] == {
        str(step): digest(out / f"update-{step}.pt") for step in (20000, 22000, 24000)
    }
    assert digest(parent) == start
    with pytest.raises(ValueError, match="already started"):
        launch("retain", prepare=False)


@pytest.mark.parametrize(
    "changed",
    [
        "direct/data/train.pkl",
        "direct/teacher/update-18000.pt",
        "reports/teacher/sdk-4000.json",
        "direct/teacher/train.yaml",
    ],
)
def test_reject_stale_pipeline(pipeline, changed):
    root, launch = pipeline
    with (root / changed).open("a") as stream:
        stream.write("seed_changed: 42\n")
    with pytest.raises(ValueError, match="Changed"):
        launch("control")


def test_failed_launch_cannot_be_retried(pipeline, monkeypatch, tmp_path):
    root, launch = pipeline
    with pytest.raises(SystemExit):
        launch("control", out=root / "direct/teacher")
    launch("control")
    with pytest.raises(ValueError, match="Different trial"):
        launch("retain", out=tmp_path / "control")

    def fail(*args, **kwargs):
        raise RuntimeError("startup failed")

    monkeypatch.setattr(trial.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="startup failed"):
        launch("control", prepare=False)
    with pytest.raises(ValueError, match="already started"):
        launch("control", prepare=False)
