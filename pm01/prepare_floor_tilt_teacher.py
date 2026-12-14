"""Stage a finite tilt-rate comparison from two measured training-only SDK replays."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from pm01.paths import digest, read, write
from pm01.prepare_floor_neighbor_teacher import copy_floor_teacher_inputs


def paired_slow_starts(first, second):
    if (
        first["split"] != "train"
        or second["split"] != "train"
        or first["cases"].keys() != second["cases"].keys()
        or first["teacher"] == second["teacher"]
        or first["panel"] != second["panel"]
    ):
        raise ValueError("Expected two different teachers with matching training conditions")
    common = {}
    for case in first["cases"].values():
        key = case["key"]
        if case["delay_ms"] != 0:
            continue
        batch = [report["cases"][f"{key}/{ms}"] for ms in (0, 40) for report in (first, second)]
        if any(c["source"] != case["source"] or c["subject"] != case["subject"] for c in batch):
            raise ValueError("Training source or person differs between trials")
        if all(
            c["orientation_failure"]
            and c["active"] >= 10
            and 2 * c["slow"] >= c["active"]
            and c["physical_readback_max"] <= 1e-5
            for c in batch
        ):
            common[key] = dict(subject=case["subject"], source=case["source"])
    return common


def prepare(parent, parent_report, comparison_report, output):
    parent = parent.resolve(strict=True)
    first, second = read(parent_report), read(comparison_report)
    common = paired_slow_starts(first, second)
    if len({r["source"] for r in common.values()}) < 8 or len({r["subject"] for r in common.values()}) < 2:
        raise ValueError("The paired training evidence did not qualify a tilt-rate trial")
    audit = read(parent / "audit.json")
    if (
        first["teacher"] != digest(parent / "teacher/last.pt")
        or audit["last"] != first["teacher"]
        or first["panel"] != digest(parent / "lying-training-panel.json")
        or audit["initial"] != digest(parent / "teacher/initial.pt")
        or audit["state"] != "COMPLETED"
    ):
        raise ValueError("SDK proof and original teacher work directory disagree")
    cfg = OmegaConf.load(parent / "teacher/train.yaml")
    if (
        cfg.callbacks.checkpoint._target_ != "pm01.retained_ppo.FloorTrunkGeometryCallback"
        or "floor_tilt_rate" in cfg.manager_env.rewards
    ):
        raise ValueError("Expected the parent teacher with original stationary poses and SDK trunk geometry")
    cfg.callbacks.checkpoint._target_ = "pm01.retained_ppo.FloorTiltRateCallback"
    cfg.manager_env.rewards.floor_tilt_rate = dict(
        _target_="isaaclab.managers.RewardTermCfg",
        func="pm01.floor_tilt_rate:tracking_floor_tilt_rate",
        weight=0.5,
        params=dict(command_name="motion"),
    )
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "trial"
        copy_floor_teacher_inputs(parent, stage)
        OmegaConf.save(cfg, stage / "teacher/train.yaml", resolve=False)
        write(
            stage / "tilt-proof.json",
            dict(
                common=common,
                parent_teacher=first["teacher"],
                comparison_teacher=second["teacher"],
                reports=[digest(parent_report), digest(comparison_report)],
                independent_test_used=False,
            ),
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "parent-report", "comparison-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
