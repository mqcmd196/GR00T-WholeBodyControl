"""Bootstrap and independently score a native simulator teacher in the same workspace."""

from pathlib import Path
import subprocess
import sys

from pm01.paths import SDK, WORK, digest, read, write


def run(args):
    gait = Path(args.native_gait).resolve() if args.native_gait else SDK
    mnn = gait / "assets/config/pm01_edu/rl_lab/policies/pm01_amp_walk.mnn"
    if not mnn.is_file():
        if args.native_gait:
            raise FileNotFoundError(mnn)
        from pm01.sources import SDK_REV, checkout

        gait = WORK / "sources/native-gait"
        checkout(
            gait,
            "https://github.com/engineai-robotics/engineai_robotics_native_sdk.git",
            SDK_REV,
            ["assets/config/pm01_edu"],
        )
    root = WORK / "speed_teacher"
    opts = [
        "--sdk",
        str(SDK),
        "--gait",
        str(gait),
        "--workers",
        str(args.workers),
        "--project",
        args.project,
    ]
    if args.no_wandb:
        opts.append("--no-wandb")
    bank = root / "prior"
    subprocess.run(
        [sys.executable, "-m", "pm01.bootstrap_velocity", *opts, "--out", str(bank)], check=True
    )
    weights = bank / "selected.npy"
    sha = digest(weights)
    if read(bank / "complete.json")["weights_sha256"] != sha:
        raise ValueError("Invalid velocity teacher prior")
    result = root / "validation.json"
    evaluation_recipe = dict(
        residual=sha,
        plant=digest(Path(__file__).with_name("native_speed.py")),
        panel=digest(Path(__file__).with_name("receding_gait.py")),
    )
    done = root / "complete.json"
    if done.is_file() and result.is_file():
        old = read(done)
        if old["recipe"] == evaluation_recipe and old["results_sha256"] == digest(result):
            return
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pm01.receding_gait",
            *opts,
            "--residual",
            str(weights),
            "--output",
            str(result),
        ],
        check=True,
    )
    report = read(result)
    write(
        done,
        dict(
            recipe=evaluation_recipe,
            results_sha256=digest(result),
            native_reference_eligible=report["eligible"],
            sonic_speed_verified=False,
            wandb=report["wandb"],
        ),
    )
