"""Replay one matched teacher restart comparison or the entire retention experiment on validation."""

import argparse
import json
from pathlib import Path

from pm01.pipeline import digest, measurements, read, teacher_decision
from pm01.retention_trial import ANCHORS, CANDIDATES, trial_inputs, verify_pipeline, verify_state
from pm01.verify_recipe import require
from pm01.verify_teacher_segment import paired_changes

STEPS = (20000, 22000, 24000)
FACTORS = ("delay", "walk", "walk_delay")


def compare(clips, original, control, retain, *, arm="retain"):
    """Keep the uninterrupted reference separate from the matched restart control."""
    require(arm in (*CANDIDATES, *ANCHORS), "Unknown candidate arm")
    require(set(original) == {12000, 18000, *STEPS}, "Missing original teacher reports")
    require(set(control) == set(retain) == set(STEPS), "Both trials require the same three reports")
    series = {"original": original, "control": control, arm: retain}
    metrics = {name: measurements(reports, "teacher") for name, reports in series.items()}
    gates = {
        name: teacher_decision({12000: original[12000], 18000: original[18000], 24000: reports[24000]})
        for name, reports in series.items()
    }
    changes = {}
    for step in STEPS:
        changes[step] = {
            "restart_effect": paired_changes(clips, original[step], control[step]),
            "retention_effect": paired_changes(clips, control[step], retain[step]),
            "relative_to_parent": paired_changes(clips, original[18000], retain[step]),
        }
    # The first checkpoint reports the trajectory. Both later measurements count for selection.
    checks = {}
    for metric in ("total", "walk", "daily", "walk40"):
        delta = [metrics[arm][k][metric] - metrics["control"][k][metric] for k in STEPS[1:]]
        checks[metric] = min(delta) >= 0 and (metric == "walk40" or sum(delta) > 0)
    return dict(
        metrics=metrics,
        paired=changes,
        teacher_gates=gates,
        retention_checks=checks,
        supports_followup=gates[arm]["continue_teacher"] and all(checks.values()),
        automatic_promotion=False,
        independent_test_used=False,
    )


def rank_eligible(results):
    """Rank the three factor trials after applying both gates, using the same restart control."""
    require(set(results) == set(FACTORS), "Expected all three factor trials")
    return _rank(results, FACTORS)


def _rank(results, arms):
    scores = {}
    for arm in arms:
        row = results[arm]
        require(
            not row["independent_test_used"]
            and all(row["metrics"][key] == results[arms[0]]["metrics"][key] for key in ("original", "control")),
            "Expected the same validation baselines",
        )
        eligible = row["teacher_gates"][arm]["continue_teacher"] and all(row["retention_checks"].values())
        require(eligible == row["supports_followup"], "Inconsistent follow-up decision")
        if eligible:
            metrics = {int(k): v for k, v in row["metrics"][arm].items()}
            late = [metrics[k] for k in STEPS[1:]]
            scores[arm] = (
                min(x["total"] for x in late),
                min(x["walk40"] for x in late),
                min(x["daily"] for x in late),
                sum(x["duration"] for x in late),
            )
    return sorted(scores, key=scores.get, reverse=True)


def verify_restart(folder, inputs):
    plan = folder / "continuation.json"
    require(
        read(plan)["inputs"] == inputs and digest(folder / "initial.pt") == inputs["parent"], "Unmatched restart"
    )
    complete = read(folder / "complete.json")
    require(
        complete["updates"] == inputs["target"]
        and complete.get("checkpoint_sha256") == digest(folder / "last.pt"),
        "Incomplete teacher trial",
    )
    legacy = "checkpoints_sha256" not in complete and "continuation_sha256" not in complete
    if legacy:
        require(inputs["arm"] in ("control", "retain"), "Missing trial provenance")
    else:
        require(complete.get("continuation_sha256") == digest(plan), "Changed trial plan")
    if inputs["arm"] in ANCHORS:
        require(digest(folder / "anchor.pt") == inputs["anchor"], "Changed retention label source")
        verify_state(folder / "anchor.pt", inputs["anchor_updates"])
    hashes = {}
    for step in STEPS:
        if step <= inputs["parent_updates"]:
            continue
        path = folder / f"update-{step}.pt"
        verify_state(path, step)
        hashes[str(step)] = digest(path)
        check = folder / f"check-{step}.json"
        if legacy or check.exists():
            require(check.is_file(), f"Missing checkpoint provenance at {step}")
            weights = read(check)["weights"]
            require(
                weights["update"] == step and weights["sha256"] == hashes[str(step)],
                f"Changed checkpoint at {step}",
            )
    require(legacy or complete.get("checkpoints_sha256") == hashes, "Changed trial checkpoints")
    require(complete["checkpoint_sha256"] == hashes[str(inputs["target"])], "Final teacher checkpoint mismatch")
    return hashes


def _load_trials(pipeline, control, candidates):
    folders = {"control": control, **candidates}
    for name, folder in folders.items():
        require(folder.is_dir(), f"Missing {name} trial: {folder}")
    work = pipeline / "direct"
    parent = verify_pipeline(pipeline, 18000)
    prepared = parent["prepared"]
    clips = read(work / "data/manifest.json")["clips"]

    def report(folder, step, sha):
        row = read(folder / f"sdk-{step}.json")
        require(row["teacher_sha256"] == sha, "Changed teacher weights")
        require(row["library_sha256"] == prepared["data/validation.pkl"], "Changed validation library")
        return row

    original = {
        step: report(pipeline / "reports/teacher", step, digest(work / f"teacher/update-{step}.pt"))
        for step in (12000, 18000, *STEPS)
    }
    control_inputs = read(control / "continuation.json")["inputs"]
    runs = {}
    for name, folder in folders.items():
        hashes = verify_restart(folder, trial_inputs(parent, name, STEPS[-1], control_inputs["project"]))
        runs[name] = {step: report(folder, step, hashes[str(step)]) for step in STEPS}
    return clips, original, runs, control_inputs["parent"]


def review(pipeline, control, retain, *, arm="retain"):
    require(arm in CANDIDATES, "Unknown candidate arm")
    clips, original, runs, _ = _load_trials(pipeline, control, {arm: retain})
    return compare(clips, original, runs["control"], runs[arm], arm=arm)


def review_factors(pipeline, control, retain, factors):
    """Replay the original pair and rank only the three factor trials against the shared control."""
    from pm01.retention_exposure import audit_exposure

    folders = {"retain": retain, **{arm: factors / arm for arm in FACTORS}}
    clips, original, runs, parent_sha = _load_trials(pipeline, control, folders)

    def contrast(before, after):
        return {step: paired_changes(clips, runs[before][step], runs[after][step]) for step in STEPS}

    baseline = compare(clips, original, runs["control"], runs["retain"])
    results = {arm: compare(clips, original, runs["control"], runs[arm], arm=arm) for arm in FACTORS}
    exposure = {arm: audit_exposure(folders[arm], arm, parent_sha) for arm in FACTORS}
    eligible = rank_eligible(results)
    return dict(
        retain=baseline,
        comparison=results,
        exposure=exposure,
        changes_from_retain={arm: contrast("retain", arm) for arm in FACTORS},
        other_contrasts={f"{arm}__walk_delay": contrast(arm, "walk_delay") for arm in ("delay", "walk")},
        eligible=eligible,
        candidate=eligible[0] if eligible else None,
        automatic_promotion=False,
        independent_test_used=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pipeline", "control", "retain", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=CANDIDATES, default="retain", help="Expected arm in --retain")
    mode.add_argument(
        "--factors",
        type=Path,
        help="Replay the original pair plus delay, walk and walk_delay under this directory",
    )
    args = parser.parse_args()
    if args.factors is None:
        result = review(args.pipeline, args.control, args.retain, arm=args.arm)
        summary = ("teacher_gates", "retention_checks", "supports_followup")
    else:
        result = review_factors(args.pipeline, args.control, args.retain, args.factors)
        summary = ("eligible", "candidate", "automatic_promotion")
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({key: result[key] for key in summary}))


if __name__ == "__main__":
    main()
