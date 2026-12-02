"""Bootstrap and independently score a native simulator teacher in the same workspace."""

from pathlib import Path
import subprocess
import sys
import tempfile
import json
import hashlib
import fcntl


def run(args):
    from pm01.paths import WORK

    root = WORK / "speed_teacher"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args)


def _run(args):
    from pm01.bootstrap_velocity import input_recipe
    from pm01.paths import SDK, WORK, digest, read, write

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
    prior_recipe = input_recipe(SDK, gait)
    if (bank / "recipe.json").is_file() and read(bank / "recipe.json") != prior_recipe:
        prior_key = hashlib.sha256(json.dumps(prior_recipe, sort_keys=True).encode()).hexdigest()[:16]
        bank = root / ("prior-" + prior_key)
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
        panel=digest(Path(__file__).with_name("gait_feedback.py")),
    )
    done = root / "complete.json"
    verified = False
    if done.is_file() and result.is_file():
        old = read(done)
        verified = old["recipe"] == evaluation_recipe and old["results_sha256"] == digest(result)
    if not verified:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pm01.gait_feedback",
                "--fixed",
                "--seed-offset",
                "19000",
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
                native_reference_eligible=report["reference_eligible"],
                sonic_speed_verified=False,
                wandb=report["wandb"],
            ),
        )

    # A completed fit is reused only if its source and bootstrapped parent match.
    signature = dict(
        bootstrap_recipe=digest(bank / "recipe.json"),
        parent=sha,
        fit=digest(Path(__file__).with_name("train_gait_feedback.py")),
        plant=evaluation_recipe["plant"],
        generations=24,
        directions=8,
    )
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    fit = root / ("delay-fit-" + key)
    shared = ["--project", args.project] + (["--no-wandb"] if args.no_wandb else [])
    if not fit.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".fit-") as tmp:
            dest = Path(tmp) / "result"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pm01.train_gait_feedback",
                    "--sdk",
                    str(SDK),
                    "--gait",
                    str(gait),
                    "--workers",
                    str(args.workers),
                    "--residual",
                    str(weights),
                    "--target",
                    "prior",
                    "--generations",
                    "24",
                    "--directions",
                    "8",
                    "--out",
                    str(dest),
                    *shared,
                ],
                check=True,
            )
            dest.rename(fit)
    accepted = read(fit / "complete.json")
    if (
        accepted["selected_sha256"] != digest(fit / "selected.npy")
        or accepted["parent_residual_sha256"] != sha
    ):
        raise ValueError("Invalid delayed teacher checkpoint")
    state = dict(
        bootstrap_dir=bank.name,
        teacher_dir=fit.name,
        teacher_sha256=accepted["selected_sha256"],
        teacher_passed=accepted["eligible"],
        teacher_wandb=accepted["wandb"],
    )
    write(root / "teacher_selection.json", state)
    if not accepted["eligible"]:
        return
    student_work = getattr(args, "student_work", None)
    policy = getattr(args, "policy", None)
    if not student_work and (WORK / "evaluation/complete.json").is_file():
        student_work = WORK
        policy = WORK / read(WORK / "evaluation/complete.json")["selected"] / "last.pt"
    if not student_work:
        return
    if not policy:
        raise ValueError("Provide the trained robot policy with --student-work")
    student_work = Path(student_work).resolve()
    # Both the generated reference and the downstream closed-loop evaluation use
    # the chosen student's model assets, even when the speed study has its own workspace.
    import os

    env = dict(os.environ, PM01_WORK=str(student_work), PM01_SDK=str(SDK))
    pack = root / "run-2p2.npz"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pm01.native_run_command",
            "--gait",
            str(gait),
            "--prior",
            str(fit / "selected.npy"),
            "--output",
            str(pack),
            "--status", str(root / "running-source.json"),
        ],
        check=True,
        env=env,
    )
    if read(root / "running-source.json")["accepted"]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pm01.sim",
                "--work",
                str(student_work),
                "--policy",
                str(policy),
                "--mode",
                "planner",
                "--run-reference",
                str(pack),
                "--official-run-start",
                "--output",
                str(root / "standing-run.json"),
            ],
            check=True,
            env=env,
        )
    retention = student_work / "data/validation.pkl"
    convert = Path(__file__).with_name("native_references.py")
    bank_key = hashlib.sha256(
        json.dumps(
            [
                state["teacher_sha256"],
                digest(convert),
                digest(student_work / "assets/pm01_edu.xml"),
                digest(Path(__file__).with_name("multimotion_audit.py")),
                digest(Path(__file__).with_name("bones_retarget.py")),
            ]
        ).encode()
    ).hexdigest()[:16]
    refs = root / ("references-" + bank_key)
    if not refs.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".refs-") as tmp:
            dest = Path(tmp) / "bank"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pm01.native_references",
                    "--work",
                    str(student_work),
                    "--sdk",
                    str(SDK),
                    "--gait",
                    str(gait),
                    "--teacher",
                    str(fit),
                    "--out",
                    str(dest),
                    "--adapt-geometry",
                    "--workers",
                    str(args.workers),
                    *shared,
                ],
                check=True,
            )
            dest.rename(refs)
    data = read(refs / "bank.json")
    valid_seeds = {
        r["seed"] for r in data["cases"].values() if r["split"] == "train" and r["qualified"]
    }
    state.update(reference_dir=refs.name, eligible_training_clips=data["accepted_train"])
    write(root / "teacher_selection.json", state)
    if len(valid_seeds) < 4:
        return
    student_inputs = [bank_key, digest(policy), digest(retention)]
    student_inputs.extend(
        digest(Path(__file__).with_name(n + ".py"))
        for n in ("native_student", "running", "sdk_training", "evaluate", "plant")
    )
    student_key = hashlib.sha256(json.dumps(student_inputs).encode()).hexdigest()[:16]
    student = root / ("student-" + student_key)
    if not (student / "student_validation.json").is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pm01.native_student",
                "--work",
                str(student_work),
                "--policy",
                str(policy),
                "--bank",
                str(refs),
                "--retention-library",
                str(retention),
                "--out",
                str(student),
                *shared,
            ],
            check=True,
        )
    report = read(student / "student_validation.json")
    if report["parent_sha256"] != digest(policy) or report["policy_sha256"] != digest(
        student / "last.pt"
    ):
        raise ValueError("Running student hash mismatch")
    state.update(
        student_dir=student.name,
        student_validation_passed=report["on_motion_validation"],
        student_wandb=report["wandb"],
    )
    write(root / "teacher_selection.json", state)
    evaluated_policy = student / "last.pt" if report["on_motion_validation"] else Path(policy)
    stop = student / "run_stop_validation.json"
    state["run_stop_validation"] = evaluate_controller_stop(
        student_work, SDK, gait, fit, evaluated_policy, stop, shared
    )
    state["run_stop_validation"]["result"] = str(stop.relative_to(root))
    write(root / "teacher_selection.json", state)


def evaluate_controller_stop(work, sdk, gait, teacher, policy, output, shared):
    from pm01.paths import digest, read

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pm01.run_stop",
            "--work",
            str(work),
            "--sdk",
            str(sdk),
            "--gait",
            str(gait),
            "--teacher",
            str(teacher),
            "--policy",
            str(policy),
            "--split",
            "validation",
            "--out",
            str(output),
            *shared,
        ],
        check=True,
    )
    result = read(output)
    if result["policy"] != digest(policy) or result["teacher"] != digest(teacher / "selected.npy"):
        raise ValueError("Stop evaluation differs from the selected teacher or SONIC policy")
    return dict(
        sha256=digest(output),
        policy_sha256=result["policy"],
        summary=result["summary"],
        wandb=result["wandb"],
    )


def main():
    import argparse
    import os

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--sdk", type=Path, required=True)
    p.add_argument("--native-gait", type=Path)
    p.add_argument(
        "--student-work", type=Path, help="Optional prepared PM01 work directory for SONIC transfer"
    )
    p.add_argument(
        "--policy", type=Path, help="Robot controller checkpoint associated with --student-work"
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    a = p.parse_args()
    if bool(a.policy) != bool(a.student_work):
        p.error("Supply both --student-work and --policy for student transfer")
    os.environ.update(PM01_WORK=str(a.work.resolve()), PM01_SDK=str(a.sdk.resolve()))
    run(a)


if __name__ == "__main__":
    main()
