"""Verify a completed Isaac teacher segment and its paired SDK reports before resuming."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

from pm01.teacher_segments import stage_marker
from pm01.verify_recipe import check_split, panel, readback, require


def scores(clips, cases):
    check_split(clips, cases)
    panel(cases, ("clip", "start"))
    sources = {row["key"]: row["source"] for row in clips}
    groups = {"all": cases}
    for row in cases:
        require(type(row["completed"]) is bool, "Invalid completion flag")
        require(math.isfinite(row["survival_s"]) and row["survival_s"] >= 0, "Invalid survival time")
        if row["start"] == "official_stand":
            groups.setdefault("official_stand", []).append(row)
        name = row["clip"]
        if sources[name].endswith(".csv"):
            category = "BONES"
        else:
            category = "LAFAN_walk" if name.startswith("walk") else "LAFAN_other"
        groups.setdefault(category, []).append(row)
    result = {
        name: dict(
            cases=len(rows),
            completed=sum(r["completed"] for r in rows),
            mean_s=mean(r["survival_s"] for r in rows),
        )
        for name, rows in groups.items()
    }
    walk40 = [r for r in groups.get("LAFAN_walk", []) if r["delay_ms"] == 40]
    return result, dict(cases=len(walk40), completed=sum(r["completed"] for r in walk40))


def verify(work, reports, milestones, *, api_factory=None, attempts=1, wait=time.sleep):
    """Check the current boundary without unpickling weights or starting a new run."""
    from pm01.paths import digest, read

    require(milestones and milestones[0] > 0 and sorted(set(milestones)) == milestones, "Invalid milestones")
    require(1 <= attempts <= 6, "Expected one to six W&B read attempts")
    recipe = read(work / "recipe.json")
    settings = recipe["settings"]
    require(settings["backend"] == "isaac", "Expected an Isaac teacher")
    folder = work / "teacher"
    stop = milestones[-1]
    total = settings["updates"]["teacher"]
    marker = read(folder / stage_marker("teacher", stop, total))
    require(marker["updates"] == stop and read(folder / "progress.json")["updates"] == stop, "Wrong end update")
    boundary_sha = digest(folder / "last.pt")
    if stop < total:
        require(not (folder / "complete.json").exists() and marker["target"] == total, "Wrong stage boundary")
        require(marker["checkpoint_sha256"] == boundary_sha, "Changed resume weights")
    prepared = read(work / "prepared.json")
    for name in ("data/manifest.json", "data/validation.pkl"):
        require(digest(work / name) == prepared[name], f"Changed input {name}")
    clips = read(work / "data/manifest.json")["clips"]
    urls = {"teacher": marker["wandb_url"]}
    downloads, expected, results = {}, {}, {}
    for step in milestones:
        name = f"sdk-{step}"
        filename = f"{name}.json"
        report = read(reports / filename)
        require(report["independent_test_used"] is False, "Only validation data may be compared")
        require(report["library_sha256"] == prepared["data/validation.pkl"], f"Wrong validation input at {step}")
        require(report["teacher_sha256"] == digest(folder / f"update-{step}.pt"), f"Wrong weights at {step}")
        if step == stop:
            require(report["teacher_sha256"] == boundary_sha, "Final SDK checkpoint differs from resume weights")
        measured, walk40 = scores(clips, report["cases"])
        require(report["scores"]["teacher"] == measured, f"SDK scores disagree at {step}")
        results[str(step)] = dict(scores=measured, walk40=walk40, report_sha256=digest(reports / filename))
        urls[name] = report["wandb"]
        downloads[name] = (reports, [filename])
        expected[name] = {f"teacher/{key}/completed": value["completed"] for key, value in measured.items()}
    receipt = dict(updates=stop, target=total, reports=results)
    if api_factory:
        failures = []
        for attempt in range(1, attempts + 1):
            try:
                receipt["wandb"] = readback(
                    api_factory(), recipe["group"], urls, downloads, {"teacher": stop}, expected_summaries=expected
                )
                receipt["attempts"] = attempt
                receipt["previous_failures"] = failures
                break
            except Exception as exc:
                failures.append(str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
                if attempt == attempts:
                    raise
                wait(15)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True, help="Directory containing sdk-UPDATE.json")
    parser.add_argument(
        "--milestones", type=int, nargs="+", required=True, help="Ascending updates ending at this boundary"
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Also verify the training run and uploaded SDK reports"
    )
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    factory = None
    if args.wandb:
        import wandb

        def factory():
            return wandb.Api(timeout=60)

    result = verify(args.work, args.reports_dir, args.milestones, api_factory=factory, attempts=4)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
