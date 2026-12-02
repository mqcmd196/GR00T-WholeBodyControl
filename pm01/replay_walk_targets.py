"""Add separate pelvis-priority training targets with verified SONIC rollouts to the motion library."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil

import joblib


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "trial", "student", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sdk-receipt", type=Path, help="Reuse the same student's paired SDK witness cases")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.workers < 1:
        p.error("Use at least one worker")
    os.environ["PM01_WORK"] = str(args.work.resolve())
    from pm01.paths import DATA, digest, read, write
    from pm01.teacher_validation import case_key, score_policy
    from pm01.walk_windows import build_library

    src = args.trial.resolve()
    folder = args.out.resolve()
    if folder.is_relative_to(DATA) or folder.is_relative_to(src.parent):
        p.error("Choose a separate output directory")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trial = read(src)
        if trial["inputs"]["intervention"] != "pelvis":
            raise ValueError("This comparison requires the pelvis-priority retargets")
        candidates = {r["clip"]: r for r in trial["candidates"] if r["geometry"]["accepted"]}
        records = {r["key"]: r for r in read(DATA / "manifest.json")["clips"] if r["split"] == "train"}
        prepared = read(DATA.parent / "prepared.json")
        if digest(DATA / "manifest.json") != prepared["data/manifest.json"]:
            raise ValueError("The original manifest changed")
        paths = {}
        for key, r in candidates.items():
            pose = r["source_pose"]
            path = src.parent / (key + ".pkl")
            if (
                pose["split"] != "train"
                or records[key]["sha256"] != pose["source_sha256"]
                or int(records[key]["start_frame"]) != pose["start_frame"]
                or digest(path) != r["candidate_sha256"]
            ):
                raise ValueError(f"Training target does not match its source: {key}")
            paths[key] = path
        keys = sorted(paths)
        if not keys:
            raise ValueError("No targets passed the geometric checks")
        policy_hash = digest(args.student)
        spec = dict(trial_sha256=digest(src), student_sha256=policy_hash, parent=prepared)
        plan_path = folder / "plan.json"
        if plan_path.exists() and read(plan_path) != spec:
            raise ValueError("Use a new directory for a different trial")
        write(plan_path, spec)
        witness = folder / "witness.json"
        if args.sdk_receipt or witness.exists():
            saved = read(args.sdk_receipt or witness)
            if saved["trial_sha256"] != spec["trial_sha256"] or saved["student_sha256"] != policy_hash:
                raise ValueError("SDK witness belongs to a different policy or targets")
            cases = saved["cases"]
        else:
            n = min(args.workers, len(keys))
            parts = joblib.Parallel(n_jobs=n)(
                joblib.delayed(score_policy)(args.student, {k: joblib.load(paths[k]) for k in keys[i::n]}, True)
                for i in range(n)
            )
            cases = [r for part in parts for r in part]
        if (
            len(cases) != len(keys) * 12
            or {case_key(r) for r in cases} != {case_key(r) for r in trial["candidate_cases"]}
            or digest(args.student) != policy_hash
        ):
            raise ValueError("Incomplete or mismatched SDK witness panel")
        write(witness, dict(trial_sha256=spec["trial_sha256"], student_sha256=policy_hash, cases=cases))
        passed = {r["clip"] for r in cases if r["start"] == "reference" and r["completed"]}
        clip_dir = folder / "clips"
        clip_dir.mkdir(exist_ok=True)
        accepted = []
        for key in sorted(passed):
            name = key + "_pelvis_replay"
            out = clip_dir / (name + ".pkl")
            shutil.copyfile(paths[key], out)
            if digest(out) != candidates[key]["candidate_sha256"]:
                raise ValueError(f"Target copy differs: {key}")
            accepted.append(dict(row=dict(records[key], key=name), sha256=digest(out)))
        if not accepted:
            raise ValueError("No corrected target has a complete reference-start rollout")
        write(
            folder / "windows.json",
            dict(
                plan_sha256=digest(plan_path),
                witness_sha256=digest(witness),
                accepted=accepted,
                no_reference_start_completion=sorted(set(keys) - passed),
            ),
        )
        build_library(folder)
        print(f"Added {len(accepted)} witnessed targets from {len(keys)} training clips")


if __name__ == "__main__":
    main()
