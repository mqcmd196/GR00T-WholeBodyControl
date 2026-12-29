"""Replay matched teacher validation trials and measure foot support at identical control ticks."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
import tempfile
from unittest.mock import patch

from pm01.verify_recipe import require
from pm01.verify_teacher_segment import paired_changes


def key(row):
    return row["clip"], row["start"], row["damping"], row["delay_ms"]


def horizon(before, after):
    """Compare through the first termination, or the standing transition if outcomes agree."""
    require(key(before) == key(after), "Mismatched conditions")
    ticks = []
    for row in (before, after):
        n = round(row["survival_s"] * 50)
        require(n > 0 and math.isclose(n / 50, row["survival_s"]), "Invalid SDK clock")
        require(row["completed"] == (row["first_failure"] is None), "Invalid termination")
        ticks.append(n)
    if before["completed"] != after["completed"]:
        require(ticks[int(before["completed"])] == min(ticks), "Failure after end of reference")
        return min(ticks)
    if before["start"] == "official_stand":
        return min(150, *ticks)
    return None


def select(clips, first, last):
    comparison = paired_changes(clips, first, last)
    for report in (first, last):
        require(
            report["student_evaluation_sha256"] is None and set(report["scores"]) == {"teacher"},
            "Expected teacher-only SDK reports",
        )
    lafan = {c["key"] for c in clips if c["split"] == "validation" and not c["source"].endswith(".csv")}
    later = {key(r): r for r in last["cases"]}
    selected = {}
    for a in first["cases"]:
        if a["clip"] in lafan:
            b = later[key(a)]
            n = horizon(a, b)
            if n is not None:
                selected[key(a)] = (a, b, n)
    require(selected, "No matching starts or changed outcomes")
    return comparison, selected


def measure(sim, cfg, actor, ref, row, stop):
    from pm01.evaluate import simulate
    from pm01.stand_training_positives import endpoints

    # Use the same termination measurements and post-step state as the original SDK evaluator.
    observe = sim.errors
    samples = {}
    checkpoints = [stop]
    if row["start"] == "official_stand" and stop > 150:
        checkpoints.insert(0, 150)
    requested = {t for end in checkpoints for t in range(max(1, end - 4), end + 1)}

    def sample(data, reference, index):
        errors = observe(data, reference, index)
        tick = index + 1
        if tick in requested:
            frame = endpoints(sim, data, reference, index, None)
            frame["errors"] = errors
            samples[tick] = frame
        return errors

    with patch.object(sim, "errors", sample):
        result = simulate(sim, cfg, actor, ref, row["delay_ms"] // 20, steps=stop)
    expected = row["first_failure"] if round(row["survival_s"] * 50) == stop else None
    require(
        result["first_failure"] == expected
        and len(result["velocity_xy_m_s"]) == stop
        and set(samples) == requested,
        f"SDK replay diverged for {key(row)}",
    )
    frames = []
    for tick in checkpoints:
        frame = samples[tick]
        window = [samples[i]["foot_load_bw_lr"] for i in range(max(1, tick - 4), tick + 1)]
        frames.append(dict(**frame, sample_count=len(window), mean_load_bw_lr=[mean(x) for x in zip(*window)]))
    return dict(full_trial_completed=row["completed"], failure_at_stop=expected, frames=frames)


def replay(work, before, after):
    import joblib
    from omegaconf import OmegaConf
    import torch

    from pm01.evaluate import OfficialStand, SDKWalk, build_references, settings, stand_pose, with_standing_start
    from pm01.modalities import load_actor
    from pm01.paths import CONFIG, SDK, digest, read

    torch.set_num_threads(1)
    direct = work / "direct"
    prepared = read(direct / "prepared.json")
    for item in ("data/validation.pkl", "data/manifest.json"):
        require(digest(direct / item) == prepared[item], f"Changed input {item}")
    config = read(direct / "recipe.json")["settings"]
    require(config["training_config"] == digest(CONFIG / "training.yaml"), "Changed teacher configuration")
    clips = read(direct / "data/manifest.json")["clips"]
    reports, policies, hashes = [], [], {}
    for step in (before, after):
        report = work / "reports/teacher" / f"sdk-{step}.json"
        weight = direct / "teacher" / f"update-{step}.pt"
        receipt = read(work / "receipts" / f"teacher-{((step + 11999) // 12000) * 12000}.json")
        for path in (report, weight):
            name = str(path.relative_to(work))
            hashes[name] = digest(path)
            require(hashes[name] == receipt["files"][name], f"Changed {name}")
        data = read(report)
        require(data["teacher_sha256"] == hashes[str(weight.relative_to(work))], "Wrong teacher")
        require(data["library_sha256"] == prepared["data/validation.pkl"], "Wrong validation library")
        reports.append(data)
        policies.append(weight)
    comparison, cases = select(clips, *reports)
    actors = [load_actor(p, student=False) for p in policies]
    cfg = settings()
    sdk = SDKWalk(cfg)
    standing = OfficialStand(cfg, stand_pose(sdk.names))
    base = SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    clamp = OmegaConf.load(base).joint_override_converter_param.damping_clamp
    gains = {"nominal": sdk.kd.copy(), "sdk": sdk.kd.clip(*clamp)}
    motions = joblib.load(direct / "data/validation.pkl")
    selected = sorted({k[0] for k in cases})
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), {k: motions[k] for k in selected})
    joined = {
        k: with_standing_start(standing, refs[k], cfg.manager_env.commands.motion.body_names)
        for k in selected
        if k.startswith("walk")
    }
    rows = []
    with torch.inference_mode():
        for condition, (a, b, stop) in cases.items():
            clip, start, drive, _ = condition
            sim, ref = (standing, joined[clip]) if start == "official_stand" else (sdk, refs[clip])
            sim.kd = gains[drive]
            left, right = [
                measure(sim, cfg, actor, ref, row, stop) for actor, row in zip(actors, (a, b), strict=True)
            ]
            rows.append(dict(condition=condition, tick=stop, before=left, after=right))
    return dict(
        updates=[before, after],
        files=hashes,
        library_sha256=prepared["data/validation.pkl"],
        comparison=comparison,
        physical_replays=2 * len(rows),
        cases=rows,
        independent_test_used=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Pipeline work directory containing direct/")
    parser.add_argument("--before", type=int, required=True)
    parser.add_argument("--after", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(0 < args.before < args.after, "Expected two increasing milestones")
    require(not args.out.exists(), "Use a fresh output file")
    os.environ["PM01_WORK"] = str(args.work.resolve() / "direct")
    result = replay(args.work, args.before, args.after)
    payload = json.dumps(result, allow_nan=False)
    with args.out.open("x") as stream:
        stream.write(payload + "\n")
    print(f"Matched {result['physical_replays']} SDK replays. Saved {args.out}")


if __name__ == "__main__":
    main()
