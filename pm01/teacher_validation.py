"""Compare the direct teacher and both SONIC stages on identical SDK validation cases."""

import argparse
import os
from pathlib import Path
from statistics import mean


def score_policy(policy, clips, student=False):
    import torch

    from pm01.evaluate import evaluate
    from pm01.modalities import load_actor

    torch.set_num_threads(1)
    actor = load_actor(policy, student=student)
    return evaluate(actor, clips)


def case_key(row):
    return row["clip"], row["start"], row["damping"], row["delay_ms"]


def compare(
    work, out, workers, project, offline, policy, *, student=False, teacher_only=False, student_only=False
):
    import joblib
    import wandb

    from pm01.paths import DATA, digest, read, write

    library = DATA / "validation.pkl"
    manifest = DATA / "manifest.json"
    prepared = read(work / "prepared.json")
    for path in (library, manifest):
        if digest(path) != prepared[str(path.relative_to(work))]:
            raise ValueError(f"Prepared input changed: {path}")
    if teacher_only and student:
        raise ValueError("A student cannot be evaluated with --teacher-only")
    if student_only and not student:
        raise ValueError("A student checkpoint is required with --student-only")
    standalone = teacher_only or student_only
    students = {}
    if not standalone:
        selected = work / "evaluation/results.json"
        if digest(selected) != read(work / "evaluation/complete.json")["results_sha256"]:
            raise ValueError("Student evaluation differs from its completion record")
        students = read(selected)["validation"]
        for stage in ("distill", "finetune"):
            if digest(work / stage / "last.pt") != students[stage]["checkpoint_sha256"]:
                raise ValueError(f"Student checkpoint differs from evaluated {stage}")
    motions = joblib.load(library)
    sources = {r["key"]: r["source"] for r in read(manifest)["clips"] if r["split"] == "validation"}
    if motions.keys() != sources.keys():
        raise ValueError("Motion library and validation split disagree")
    keys = sorted(motions)
    width = min(workers, len(keys))
    # Every case starts in a fresh simulator state, so clips can be distributed by name.
    chunks = [{key: motions[key] for key in keys[i::width]} for i in range(width)]
    candidate = "student_candidate" if student else "teacher"
    title = "SONIC distillation comparison" if student else "Direct teacher and SONIC in the same SDK"
    if student_only:
        title = "PM01 standalone SONIC student"
    with wandb.init(
        project=project,
        group=read(work / "recipe.json")["group"],
        name="PM01 teacher milestone" if teacher_only else title,
        dir=str(out.parent),
        mode="disabled" if offline else "online",
    ) as run:
        parts = joblib.Parallel(n_jobs=width)(
            joblib.delayed(score_policy)(policy, chunk, student) for chunk in chunks
        )
        rows = sorted((r for part in parts for r in part), key=case_key)
        if standalone:
            from pm01.verify_recipe import check_split, panel as verify_panel

            check_split(read(manifest)["clips"], rows)
            verify_panel(rows, ("clip", "start"))
        cases = {candidate: rows, **{stage: item["cases"] for stage, item in students.items()}}
        panel = {case_key(r) for r in rows}
        scores = {}
        for stage, evaluated in cases.items():
            if len(evaluated) != len(panel) or {case_key(r) for r in evaluated} != panel:
                raise ValueError(f"SDK case mismatch for {stage}")
            groups = {"all": evaluated, "official_stand": [r for r in evaluated if r["start"] == "official_stand"]}
            for row in evaluated:
                name = row["clip"]
                group = (
                    "BONES"
                    if sources[name].endswith(".csv")
                    else ("LAFAN_walk" if name.startswith("walk") else "LAFAN_other")
                )
                groups.setdefault(group, []).append(row)
            scores[stage] = {
                name: dict(
                    cases=len(grp),
                    completed=sum(r["completed"] for r in grp),
                    mean_s=mean(r["survival_s"] for r in grp),
                )
                for name, grp in groups.items()
                if grp
            }
            run.summary.update({f"{stage}/{name}/completed": v["completed"] for name, v in scores[stage].items()})
        write(
            out,
            dict(
                **{f"{candidate}_sha256": digest(policy)},
                library_sha256=digest(library),
                student_evaluation_sha256=None if standalone else digest(selected),
                cases=rows,
                scores=scores,
                independent_test_used=False,
                wandb=run.url,
            ),
        )
        if not offline:
            run.save(str(out), base_path=str(out.parent), policy="now")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--teacher-only", action="store_true", help="Score a teacher before distillation")
    parser.add_argument(
        "--student-only", action="store_true", help="Score a SONIC checkpoint before PPO or export"
    )
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--checkpoint", type=Path, help="Direct teacher to compare with the original students")
    checkpoint.add_argument(
        "--student-checkpoint", type=Path, help="SONIC policy to compare with the original students"
    )
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    if args.teacher_only and args.student_checkpoint:
        parser.error("--teacher-only cannot be used with --student-checkpoint")
    if args.student_only and not args.student_checkpoint:
        parser.error("--student-only requires --student-checkpoint")
    if args.workers < 1:
        parser.error("--workers must be positive")
    work = args.work.resolve()
    os.environ["PM01_WORK"] = str(work)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    policy = (args.student_checkpoint or args.checkpoint or work / "teacher/last.pt").resolve()
    compare(
        work,
        out,
        args.workers,
        args.project,
        args.no_wandb,
        policy,
        student=args.student_checkpoint is not None,
        teacher_only=args.teacher_only,
        student_only=args.student_only,
    )


if __name__ == "__main__":
    main()
