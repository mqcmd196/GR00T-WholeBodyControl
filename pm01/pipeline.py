"""Run the full-data PM01 recipe locally or with a synchronous runner for each training stage."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from pm01.teacher_segments import stage_marker
from pm01.verify_recipe import readback, require, selection, verify
from pm01.verify_teacher_segment import scores, verify as verify_segment

PACKAGE = Path(__file__).resolve().parent
CONFIG = PACKAGE / "config"
STUDENT_STEPS = (1200, 4000, 6400, 7200, 8000)
STAGES = ("prepare", "teacher", "distill", "finetune", "evaluate")
PATHS = ("bones", "lafan", "smpl_dir", "sdk", "description", "checkpoint", "planner", "gmr_source")
DEFAULTS = dict(
    teacher_target=48000,
    teacher_end=36000,
    select_teacher=30000,
    project="GEAR_SONIC_PM01_EDU",
    workers=2,
    no_wandb=False,
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path, data):
    """An existing decision must agree on resume. Never rewrite a verified stage."""
    if path.exists():
        require(read(path) == data, f"Changed pipeline record: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def teacher_steps(end):
    """Numbered checkpoints to retain and score in a segment ending at end."""
    require(12000 <= end <= 48000 and end % 12000 == 0, "Invalid teacher boundary")
    interval = 4000 if end == 12000 else 2000
    return list(range(end - 12000 + interval, end + 1, interval))


def measurements(reports, label):
    # Derive the groups from the pinned motion catalogue, including the BONES walks.
    with (CONFIG / "motions.tsv").open() as stream:
        clips = [r for r in csv.DictReader(stream, delimiter="\t") if r["split"] in ("train", "validation")]
    metrics = {}
    require(len({r["library_sha256"] for r in reports.values()}) == 1, "Mixed validation libraries")
    for step, report in reports.items():
        require(
            report["independent_test_used"] is False
            and report["student_evaluation_sha256"] is None
            and set(report["scores"]) == {label},
            "Expected standalone SDK validation",
        )
        groups, walk40 = scores(clips, report["cases"])
        require(groups == report["scores"][label], f"Wrong validation scores at {step}")
        require(groups["all"]["cases"] == 612 and walk40["cases"] == 32, "Wrong full validation panel")
        metrics[step] = dict(
            total=groups["all"]["completed"],
            duration=groups["all"]["mean_s"],
            walk=groups["LAFAN_walk"]["completed"],
            walk40=walk40["completed"],
            daily=groups["LAFAN_other"]["completed"],
            bones=groups["BONES"]["completed"],
        )
    return metrics


def teacher_decision(reports):
    steps = sorted(reports)
    first = steps == [4000, 8000, 12000]
    require(
        first or steps in ([12000, 18000, 24000], [24000, 30000, 36000], [36000, 42000, 48000]),
        "Wrong teacher decision points",
    )
    data = measurements(reports, "teacher")
    a, b, c = (data[k] for k in steps)
    checks = dict(
        completed=a["total"] < b["total"] < c["total"], duration=a["duration"] < b["duration"] < c["duration"]
    )
    for k in ("walk", "walk40"):
        checks[k] = c[k] >= b[k] if first else min(b[k], c[k]) >= a[k]
    if not first:
        checks.update(daily=c["daily"] >= a["daily"], bones=c["bones"] >= a["bones"])
    return dict(checks=checks, continue_teacher=all(checks.values()))


def student_decision(reports):
    require(sorted(reports) == [7200, 8000], "Expected both standalone student milestones")
    checks = {}
    for step, m in measurements(reports, "student_candidate").items():
        checks[str(step)] = dict(
            total=m["total"] > 376,
            duration=m["duration"] > 7.715686274509804,
            walk=m["walk"] >= 44,
            walk40=m["walk40"] >= 13,
            daily=m["daily"] >= 16,
            bones=m["bones"] >= 316,
        )
    return dict(checks=checks, recommend_ppo=all(all(row.values()) for row in checks.values()))


def runner_digest(path):
    path = Path(path)
    require(
        path.is_absolute() and path.is_file() and os.access(path, os.X_OK),
        "Expected an absolute executable stage runner",
    )
    return digest(path)


def plan(args):
    path = args.work / "pipeline.json"
    supplied = {k: getattr(args, k) for k in (*DEFAULTS, *PATHS) if getattr(args, k) is not None}
    for name in PATHS:
        if name in supplied:
            supplied[name] = str(supplied[name].resolve())
    if args.stage_runner is not None:
        supplied["stage_runner"] = str(args.stage_runner)
    if path.exists():
        options = read(path)["options"]
        require(
            all(options.get(k) == v for k, v in supplied.items()), "Resume options differ from the recorded plan"
        )
    else:
        require(
            all(p.name == ".pipeline.lock" for p in args.work.iterdir()), "Start in an empty pipeline directory"
        )
        options = {**DEFAULTS, **supplied}
        if "stage_runner" in options:
            options["stage_runner_sha256"] = runner_digest(options["stage_runner"])
    if "stage_runner" in options:
        require(runner_digest(options["stage_runner"]) == options["stage_runner_sha256"], "Changed stage runner")
    require(
        all(options.get(k) for k in ("bones", "lafan", "smpl_dir")),
        "Supply --bones, --lafan and --smpl-dir on first use",
    )
    require(options["workers"] > 0, "Expected positive worker count")
    end, target = options["teacher_end"], options["teacher_target"]
    teacher_steps(end)
    teacher_steps(target)
    require(end <= target, "Teacher stop exceeds the training target")
    require(
        options["select_teacher"]
        in {step for boundary in range(12000, end + 1, 12000) for step in teacher_steps(boundary)},
        "Select a retained teacher milestone",
    )
    if args.teacher_until is not None:
        teacher_steps(args.teacher_until)
        require(
            args.through == "teacher" and args.teacher_until <= end,
            "Use --teacher-until within --teacher-end and with --through teacher",
        )
    require(
        not args.pause_before_sdk or args.through in ("teacher", "distill"),
        "--pause-before-sdk requires --through teacher or distill",
    )
    # The stage trainers also pin the G1 release, the SDK and each original motion.
    files = [
        "pipeline.py",
        "__main__.py",
        "learning.py",
        "distill.py",
        "teacher_validation.py",
        "verify_teacher_segment.py",
        "config/motions.tsv",
        "config/training.yaml",
        "config/student.yaml",
    ]
    record(path, dict(options=options, source_sha256={f: digest(PACKAGE / f) for f in files}))
    return options


def remote(check):
    import wandb

    for attempt in range(4):
        try:
            return check(wandb.Api(timeout=90))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(15)


class Pipeline:
    def __init__(self, root, options, *, sdk_only=False):
        self.sdk_only = sdk_only
        self.root, self.options = root, options
        self.direct, self.student = root / "direct", root / "student"
        self.arm = root / "arm"
        self.active = root / "runner-active.json"
        self.online = not options["no_wandb"]
        self.common = ["--workers", str(options["workers"]), "--project", options["project"]]
        if not self.online:
            self.common.append("--no-wandb")
        self.env = os.environ.copy()
        for name in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_RUN_GROUP", "PM01_TEACHER_SEGMENT", "PM01_KEEP_EVERY"):
            self.env.pop(name, None)
        for key in ("sdk", "description"):
            self.env["PM01_" + key.upper()] = options.get(key, str(self.direct / "sources" / key))

    def pending(self, name):
        # A trainer may have written its marker before Slurm accounted for its exit.
        return self.active.exists() and read(self.active)["stage"] == name

    def command(self, name, module, args, **env):
        require(
            not self.sdk_only or module == "pm01.teacher_validation",
            f"Missing {name}. --sdk-only cannot train, copy weights or generate an export",
        )
        argv = [sys.executable, "-u", "-m", module, *map(str, args)]
        runner = self.options.get("stage_runner") if module == "pm01" else None
        if runner:
            require(runner_digest(runner) == self.options["stage_runner_sha256"], "Changed stage runner")
            reconnect = self.active.exists()
            record(self.active, dict(stage=name, argv=argv))
            env.update(PM01_PIPELINE_WORK=str(self.root), PM01_STAGE_RECONNECT=str(int(reconnect)))
            argv = [runner, name, *argv]
        log = self.root / "logs" / (name + ".log")
        log.parent.mkdir(exist_ok=True)
        print(f"Running {name}. Log in {log}", flush=True)
        with log.open("a") as output:
            subprocess.run(
                argv,
                check=True,
                cwd=PACKAGE.parent,
                env={**self.env, **env},
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        if runner:
            self.active.unlink()

    def train(self, step, stage, until=None, distilled_only=False):
        o = self.options
        teacher = stage in ("prepare", "teacher")
        work = self.direct if teacher else self.student
        count = o["teacher_target"] if teacher else o["select_teacher"]
        args = [
            "--work",
            work,
            "--through",
            stage,
            "--teacher-updates",
            count,
            "--profile",
            "full",
            "--backend",
            "isaac",
            "--envs",
            1024,
            "--save-every",
            100,
            *self.common,
        ]
        for key in PATHS:
            if key in o:
                args.extend(["--" + key.replace("_", "-"), o[key]])
        env = {}
        if until:
            args.extend(["--teacher-until", until])
            env["PM01_KEEP_EVERY"] = "4000" if until == 12000 else "2000"
        if stage == "distill":
            env["PM01_KEEP_EVERY"] = "400"
            if self.online:
                env.update(WANDB_RUN_ID=read(work / "recipe.json")["group"] + "-distill", WANDB_RESUME="allow")
        if stage == "evaluate":
            args.extend(["--features", "all", "--pico-preview", "--arm-height-output", self.arm])
            if distilled_only:
                args.extend(["--integrate-distilled", self.root / "reports/distill/sdk-8000.json"])
        self.command(step, "pm01", args, **env)

    def receipt(self, name, files, **fields):
        hashes = {str(p.relative_to(self.root)): digest(p) for p in files}
        record(self.root / "receipts" / (name + ".json"), dict(files=hashes, **fields))

    def done(self, name):
        path = self.root / "receipts" / (name + ".json")
        if not path.exists():
            return None
        item = read(path)
        for key, sha in item["files"].items():
            require(digest(self.root / key) == sha, f"Changed completed stage {name}: {key}")
        return item

    def prepare(self):
        if self.done("prepare"):
            return
        if self.pending("prepare") or not all(
            (self.direct / file).is_file() for file in ("assets/sdk_drive.json", "prepared.json")
        ):
            self.train("prepare", "prepare")
        prepared = read(self.direct / "prepared.json")
        require(
            set(prepared) == {"data/train.pkl", "data/validation.pkl", "data/manifest.json", "assets/g1_policy.pt"}
            and all(digest(self.direct / k) == sha for k, sha in prepared.items()),
            "Invalid preparation",
        )
        self.receipt(
            "prepare",
            [self.direct / k for k in (*prepared, "recipe.json", "prepared.json", "assets/sdk_drive.json")],
        )

    def reports(self, stage, steps):
        student = stage == "distill"
        work = self.student if student else self.direct
        folder = self.root / "reports" / stage
        prepared = read(work / "prepared.json")
        result, files = {}, []
        for step in steps:
            checkpoint = work / stage / f"update-{step}.pt"
            out = folder / f"sdk-{step}.json"
            require(checkpoint.is_file(), f"Missing retained weights: {checkpoint}")
            if not out.exists():
                params = (
                    ["--student-only", "--student-checkpoint"] if student else ["--teacher-only", "--checkpoint"]
                )
                self.command(
                    f"{stage}-sdk-{step}",
                    "pm01.teacher_validation",
                    [*params, checkpoint, "--work", work, "--out", out, *self.common],
                    CUDA_VISIBLE_DEVICES="",
                )
            report = read(out)
            label = "student_candidate" if student else "teacher"
            require(
                report["library_sha256"] == prepared["data/validation.pkl"]
                and report[label + "_sha256"] == digest(checkpoint),
                f"Wrong {stage} SDK inputs at {step}",
            )
            result[step] = report
            files.extend([checkpoint, out])
        measurements(result, label)
        return result, files

    def segment(self, end, pause):
        name = f"teacher-{end}"
        previous = self.done(name)
        if previous:
            # Never authorize a later segment based only on a cached boolean.
            points = [4000, 8000, 12000] if end == 12000 else [end - 12000, end - 6000, end]
            reports = {k: read(self.root / f"reports/teacher/sdk-{k}.json") for k in points}
            require(previous["decision"] == teacher_decision(reports), "Stale teacher decision")
            return previous["decision"]
        target = self.options["teacher_target"]
        folder = self.direct / "teacher"
        marker = folder / stage_marker("teacher", end, target)
        if self.pending(name) or not marker.exists():
            self.train(name, "teacher", until=end)
        require(
            read(marker)["updates"] == end and digest(folder / "last.pt") == digest(folder / f"update-{end}.pt"),
            "Teacher did not reach its boundary",
        )
        if pause:
            return None
        steps = teacher_steps(end)
        reports, files = self.reports("teacher", steps)
        location = self.root / "reports/teacher"
        if end > 12000:
            reports[end - 12000] = read(location / f"sdk-{end - 12000}.json")
        points = [4000, 8000, 12000] if end == 12000 else [end - 12000, end - 6000, end]
        decision = teacher_decision({k: reports[k] for k in points})

        def check(api):
            return verify_segment(self.direct, location, steps, api_factory=(lambda: api) if api else None)

        audit = remote(check) if self.online else check(None)
        self.receipt(name, [marker, *files], decision=decision, audit=audit)
        return decision

    def branch(self):
        if self.done("select"):
            return
        step = self.options["select_teacher"]
        report = self.root / "reports/teacher" / f"sdk-{step}.json"
        if not self.student.exists():
            self.command(
                "select",
                "pm01.select_teacher",
                ["--work", self.direct, "--update", step, "--report", report, "--out", self.student],
            )
        from pm01.select_teacher import check_selection

        data = check_selection(self.student, read(self.student / "recipe.json"))
        require(
            data["selected"] == step
            and data["trained"] == self.options["teacher_end"]
            and data["source_group"] == read(self.direct / "recipe.json")["group"]
            and data["report_sha256"] == digest(report),
            "Different selected teacher",
        )
        self.receipt(
            "select",
            [
                self.student / k
                for k in (
                    "teacher/selection.json",
                    "teacher/last.pt",
                    "teacher/validation.json",
                    "prepared.json",
                    "recipe.json",
                    "assets/sdk_drive.json",
                )
            ],
        )

    def distill(self, pause):
        previous = self.done("distill")
        if previous:
            reports = {k: read(self.root / f"reports/distill/sdk-{k}.json") for k in (7200, 8000)}
            require(previous["decision"] == student_decision(reports), "Stale PPO decision")
            return previous["decision"]
        folder = self.student / "distill"
        marker = folder / "complete.json"
        if self.pending("distill") or not marker.exists():
            self.train("distill", "distill")
        require(
            read(marker)["updates"] == 8000 and digest(folder / "last.pt") == digest(folder / "update-8000.pt"),
            "Student did not reach 8000 updates",
        )
        if pause:
            return None
        data, files = self.reports("distill", STUDENT_STEPS)
        decision = student_decision({k: data[k] for k in [7200, 8000]})
        urls = {"distill": read(marker)["wandb_url"]}
        downloads, expected = {}, {}
        for k, r in data.items():
            key = f"sdk-{k}"
            urls[key] = r["wandb"]
            downloads[key] = (self.root / "reports/distill", [key + ".json"])
            expected[key] = {
                f"student_candidate/{g}/completed": s["completed"]
                for g, s in r["scores"]["student_candidate"].items()
            }

        def check(api):
            return readback(
                api,
                read(self.student / "recipe.json")["group"],
                urls,
                downloads,
                {"distill": 8000},
                expected_summaries=expected,
            )

        self.receipt(
            "distill",
            [marker, folder / "last.pt", *files],
            decision=decision,
            wandb=remote(check) if self.online else {},
        )
        return decision

    def finish(self, ppo, through):
        folder = self.student / "finetune"
        marker = folder / "complete.json"
        if ppo:
            if not self.done("finetune"):
                if self.pending("finetune") or not marker.exists():
                    self.train("finetune", "finetune")
                require(read(marker)["updates"] == 6000, "Incomplete PPO")
                self.receipt("finetune", [marker, folder / "last.pt"])
        else:
            require(not folder.exists(), "PPO artifacts found after a failed validation gate")
            print("Both student milestones must pass. Skipping PPO.", flush=True)
        if through == "finetune":
            return
        if not self.done("evaluate"):
            if self.pending("evaluate") or not (self.student / "modes/complete.json").is_file():
                # Protect an existing SDK selection from automatic reevaluation on resume.
                if not self.pending("evaluate") and (self.student / "evaluation/complete.json").exists():
                    selection(self.student, distilled_only=not ppo)
                self.train("evaluate", "evaluate", distilled_only=not ppo)
            if not (self.arm / "manifest.json").exists():
                # A packaging failure must never repeat the input models or their SDK trials.
                verified = verify(self.student, all_modes=True, pico=True, distilled_only=not ppo)
                self.command(
                    "arm",
                    "pm01.arm_bundle",
                    [
                        "--work",
                        self.student,
                        "--policy",
                        self.student / verified["selected"] / "last.pt",
                        "--output",
                        self.arm,
                    ],
                )

            def check(api):
                return verify(
                    self.student, all_modes=True, pico=True, arm=self.arm, api=api, distilled_only=not ppo
                )

            result = remote(check) if self.online else check(None)
            self.receipt(
                "evaluate",
                [
                    self.student / "evaluation/complete.json",
                    self.student / "evaluation/results.json",
                    self.student / "evaluation/pm01.pt",
                    self.student / "modes/complete.json",
                    self.arm / "manifest.json",
                    *[self.arm / k for k in read(self.arm / "manifest.json")["sha256"]],
                ],
                result=result,
            )
        else:
            verify(self.student, all_modes=True, pico=True, arm=self.arm, distilled_only=not ppo)
        print(f"Verified integration in {self.root / 'receipts/evaluate.json'}", flush=True)

    def run(self, args):
        self.prepare()
        if args.through == "prepare":
            return
        end = args.teacher_until or self.options["teacher_end"]
        for step in range(12000, end + 1, 12000):
            pause = args.through == "teacher" and step == end and args.pause_before_sdk
            decision = self.segment(step, pause)
            if step < end:
                require(decision["continue_teacher"], f"Teacher {step} did not pass continuation checks")
        if args.through == "teacher":
            return
        self.branch()
        decision = self.distill(args.through == "distill" and args.pause_before_sdk)
        if args.through != "distill":
            self.finish(decision["recommend_ppo"], args.through)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    for key in PATHS:
        p.add_argument("--" + key.replace("_", "-"), type=Path)
    for key in ("teacher_target", "teacher_end", "select_teacher", "workers"):
        p.add_argument("--" + key.replace("_", "-"), type=int)
    p.add_argument(
        "--stage-runner",
        type=Path,
        help="Absolute synchronous executable. Receives the stage name and Python argv",
    )
    p.add_argument("--project")
    p.add_argument("--no-wandb", action="store_true", default=None)
    p.add_argument("--through", choices=STAGES, default="evaluate")
    p.add_argument("--teacher-until", type=int)
    switch = p.add_mutually_exclusive_group()
    switch.add_argument(
        "--pause-before-sdk",
        action="store_true",
        help="Return after the requested teacher or distillation training boundary",
    )
    switch.add_argument(
        "--sdk-only", action="store_true", help="Allow only SDK evaluations and checks of existing stages"
    )
    args = p.parse_args()
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ["PM01_WORK"] = str(args.work / "student")
    with (args.work / ".pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline = Pipeline(args.work, plan(args), sdk_only=args.sdk_only)
        pipeline.run(args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"Stage failed with status {exc.returncode}. See the stage log.", file=sys.stderr)
        raise SystemExit(exc.returncode if exc.returncode > 0 else 128 - exc.returncode) from None
