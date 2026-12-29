#!/usr/bin/env python3
"""Example synchronous PM01 stage runner. The driver, interpreter and data must share a filesystem."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

CPUS_PER_TASK = 32
SACCT_BACKOFF_SECONDS = (5, 10, 20, 40, 80, 120)
TRANSIENT_SACCT_ERRORS = (
    "unable to contact slurm controller",
    "failed to fetch remote configs",
    "failed to fetch config",
    "could not establish a configuration source",
    "connection refused",
    "connection reset by peer",
    "timed out",
    "temporary failure in name resolution",
)


def command(*args, **options):
    return subprocess.check_output(args, text=True, timeout=120, **options).strip()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def accounting_row(number):
    """Retry only a read of an already recorded allocation. Validate every returned row in wait()."""
    query = ("sacct", "-nPX", "-j", number, "-o", "JobIDRaw,JobName%80,State,ExitCode,ElapsedRaw")
    for attempt in range(len(SACCT_BACKOFF_SECONDS) + 1):
        try:
            return command(*query, stderr=subprocess.PIPE)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            if isinstance(exc, subprocess.CalledProcessError):
                error = os.fsdecode(exc.stderr or "").strip()
                if error:
                    print(error, file=sys.stderr, flush=True)
                if exc.returncode < 0 or not any(msg in error.lower() for msg in TRANSIENT_SACCT_ERRORS):
                    raise
            if attempt == len(SACCT_BACKOFF_SECONDS):
                raise
            delay = SACCT_BACKOFF_SECONDS[attempt]
            print(
                f"sacct for job {number} failed ({type(exc).__name__}). "
                f"Retrying this query in {delay}s ({attempt + 1}/{len(SACCT_BACKOFF_SECONDS)}).",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


def wait(path, job, *, terminal_only=False):
    """Use the accounting record for this allocation. An empty queue alone is inconclusive."""
    missing = 0
    while "returncode" not in job:
        row = accounting_row(job["id"])
        if not row and missing < 6:
            missing += 1
            time.sleep(10)
            continue
        if len(row.splitlines()) != 1:
            raise RuntimeError(f"Missing or ambiguous Slurm record for {path}")
        number, name, status, code, elapsed = row.split("|")
        if (number, name) != (job["id"], job["name"]):
            raise RuntimeError(f"Slurm identity mismatch for {path}")
        state = status.split()[0]
        if state in {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "STAGE_OUT", "SUSPENDED", "SIGNALING"}:
            if terminal_only:
                raise RuntimeError(f"Unconfirmed release of job {number}. Check Slurm before resuming")
            missing = 0
            time.sleep(20)
            continue
        if state not in {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED"}:
            raise RuntimeError(f"Check job {number} in state {state} before resuming")
        rc = 0
        if (state, code) != ("COMPLETED", "0:0"):
            rc = int(code.split(":")[0])
            if not 1 <= rc <= 255:
                rc = 1
        job.update(state=state, exit_code=code, elapsed_seconds=int(elapsed), returncode=rc)
        save(path, job)
    print(f"Job {job['id']} {job['state']} {job['exit_code']}", flush=True)
    return job["returncode"]


def run(path, stage, argv):
    # Record the submission attempt before calling sbatch, even if its reply is lost.
    fingerprint = hashlib.sha256(json.dumps([str(Path.cwd()), *argv]).encode()).hexdigest()
    if path.exists():
        job = json.loads(path.read_text())
        if not job.get("id") or job["argv_sha256"] != fingerprint:
            raise RuntimeError(f"Unconfirmed submission or changed command. Inspect {path} and Slurm")
    else:
        if os.environ.get("PM01_STAGE_RECONNECT") == "1":
            raise RuntimeError(f"Refusing to resubmit without the original record {path}")
        job = dict(name=f"pm01-{stage}-{uuid.uuid4().hex[:10]}", argv_sha256=fingerprint, released=False)
        save(path, job)
        # Avoid inherited array, wait or resource settings. Keep site account and QoS if configured.
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SBATCH_") or k in {"SBATCH_ACCOUNT", "SBATCH_QOS"}
        }
        reply = command(
            "sbatch",
            "--hold",
            "--parsable",
            "--export=ALL",
            "--partition=gpu",
            "--nodes=1",
            "--ntasks=1",
            "--gpus=nvidia_gb200:1",
            f"--cpus-per-task={CPUS_PER_TASK}",
            "--time=10:00:00",
            "--no-requeue",
            f"--job-name={job['name']}",
            f"--chdir={Path.cwd()}",
            f"--output={path.parent}/{stage}-%j.out",
            str(Path(__file__).resolve()),
            "--execute",
            *argv,
            env=env,
        )
        number = reply.split(";")[0]
        if not number.isdigit():
            raise RuntimeError(f"Unknown submission status. Inspect {path} and Slurm")
        job["id"] = number
        save(path, job)
    number = job["id"]
    print(f"Checking {stage} job {number}. Record in {path}", flush=True)
    if not job["released"] and "returncode" not in job:
        try:
            fields = command("scontrol", "show", "job", "-o", number).split()
        except subprocess.CalledProcessError:
            # The driver may have died after release and outlived Slurm's controller cache.
            if not job.get("release_requested"):
                raise
            return wait(path, job, terminal_only=True)
        expected = {
            f"JobId={number}",
            f"JobName={job['name']}",
            "TimeLimit=10:00:00",
            "Requeue=0",
            "TresPerJob=gres/gpu:nvidia_gb200:1",
        }
        if not expected.issubset(fields):
            raise RuntimeError(f"Unexpected Slurm allocation for {path}")
        if "JobState=PENDING" in fields and "Reason=JobHeldUser" in fields:
            job["release_requested"] = True
            save(path, job)
            command("scontrol", "release", number)
        elif not job.get("release_requested"):
            raise RuntimeError(f"Expected a held job. Inspect {path} and Slurm")
        job["released"] = True
        save(path, job)
    return wait(path, job)


def main():
    stage, *argv = sys.argv[1:]
    if stage == "--execute":
        # Slurm runs its spooled copy of this file with the original argument vector.
        if expected := os.environ.get("PM01_CHECKOUT_SHA256"):
            snapshot = Path(os.environ["PM01_PIPELINE_WORK"]) / "checkout"
            if (
                Path.cwd() != snapshot
                or hashlib.sha256((snapshot / "manifest.json").read_bytes()).hexdigest() != expected
            ):
                raise RuntimeError("Wrong Slurm checkout or manifest")
            sys.path.insert(0, str(snapshot))
            from pm01.pipeline import check_inputs, read, verify_checkout

            verify_checkout(snapshot, read(snapshot / "manifest.json")["files"])
            check_inputs(snapshot, modes=os.environ["PM01_CHECKOUT_STAGE"] == "evaluate")
        os.execv(argv[0], argv)
    if not re.fullmatch(r"prepare|teacher-(12000|24000|36000|48000)|distill|finetune|evaluate", stage):
        raise ValueError(f"Unknown stage {stage}")
    folder = Path(os.environ["PM01_PIPELINE_WORK"]) / "slurm"
    folder.mkdir(exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        # A previous runner can outlive its driver. Rejoin after it records the result.
        reconnect = os.environ.get("PM01_STAGE_RECONNECT") == "1"
        fcntl.flock(lock, fcntl.LOCK_EX if reconnect else fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(folder / f"{stage}.json", stage, argv)


if __name__ == "__main__":
    raise SystemExit(main())
