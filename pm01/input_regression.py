"""Replay and compare PM01 controllers on a fixed, simulated 60 ms input panel."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from pm01.verify_recipe import panel, require

CONFIG = Path(__file__).with_name("config")
MODES = ("smpl", "pico", "three", "five", "reconnect")
INPUTS = {
    "smpl": "simulated_pico_smpl24",
    "pico": "simulated_pico_smpl24",
    "three": "head_and_hands",
    "five": "head_hands_and_ankles",
    "reconnect": "head_hands_and_ankles",
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split():
    fixed = read(CONFIG / "input_validation.json")
    with (CONFIG / "motions.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    clips = {r["key"]: r for r in rows if r["split"] == "validation"}
    selected = {key: clips[key] for key in fixed["development"]}
    people = {r["subject"] for r in selected.values()}
    require(
        people == set(fixed["subjects"])
        and len(people) == 13
        and len(selected) == len(fixed["development"]) == 15
        and set(selected) == set(fixed["smpl"]),
        "Unexpected input panel",
    )
    require(not people.intersection(r["subject"] for r in rows if r["split"] == "train"), "Subject overlap")
    return fixed, selected


def measurement(row, reconnect):
    duration, seconds = row["duration_s"], row["survival_s"]
    require(0 < seconds <= duration <= 10 and math.isclose(seconds * 50, round(seconds * 50)), "Wrong time")
    n = round(seconds * 50)
    require(type(row["completed"]) is bool and row["completed"] == (row["first_failure"] is None), "Wrong result")
    require(not row["completed"] or seconds == duration, "Premature completion")
    arm, feet = row["distal_arm_squared_error_m2"], row["ankle_squared_error_m2"]
    require(len(arm) == len(feet) == n and all(len(pair) == 2 for pair in feet), "Incomplete limb measurements")
    require(all(math.isfinite(x) and x >= 0 for x in arm), "Invalid arm error")
    require(all(math.isfinite(x) and x >= 0 for pair in feet for x in pair), "Invalid ankle error")
    if reconnect:
        # Right missing on [18, 43) and [66, 88), left missing on [43, 109).
        both = max(0, min(n, 88) - 66)
        one = max(0, min(n, 109) - 18) - both
        require(
            (row["one_ankle_frames"], row["both_ankles_missing_frames"], row["frames_after_reconnection"])
            == (one, both, max(0, n - 109)),
            "Unexpected ankle outage exposure",
        )


def index(report, mode, subjects, plan_sha):
    require(
        report["split"] == "development"
        and report["independent_test_used"] is False
        and report["plan_sha256"] == plan_sha
        and report["buffer_ms"] == 60
        and report["input"] == INPUTS[mode]
        and report["measure_ankles"]
        and not report["missing_recordings"]
        and not report["smpl_forecast"]
        and not report["ankle_dropout"]
        and "ankle_support_memory" not in report
        and bool(report.get("alternating_ankle_reconnect")) == (mode == "reconnect")
        and bool(report.get("pico_adaptive")) == (mode == "pico")
        and ("pico_forecast_sha256" in report) == (mode == "pico")
        and not any(
            report.get(k)
            for k in (
                "diagnostic_recorded_channels",
                "hold_planted_ankle",
                "three_point_fallback_sha256",
                "simultaneous_ankle_dropout_frames",
                "adapter_training_controller_sha256",
            )
        ),
        f"Unexpected protocol for {mode}",
    )
    rows = report["cases"]
    require(panel(rows, ("clip",)) == {(k,) for k in subjects}, "Unexpected validation clips")
    for row in rows:
        require(row["subject"] == subjects[row["clip"]], "Wrong person")
        measurement(row, mode == "reconnect")
    saved = report["summary"]
    require(
        saved["conditions"] == len(rows)
        and saved["completed"] == sum(r["completed"] for r in rows)
        and math.isclose(saved["mean_s"], mean(r["survival_s"] for r in rows)),
        "Inconsistent SDK summary",
    )
    return {(r["clip"], r["damping"], r["delay_ms"]): r for r in rows}


def compare(before, after):
    """Only compare limb errors while both simulated robots are still being scored."""
    require(before and before.keys() == after.keys(), "Different trials")
    arm, foot = [0.0, 0.0], [0.0, 0.0]
    frames = 0
    for key, old in before.items():
        new = after[key]
        require(
            old["duration_s"] == new["duration_s"] and old["subject"] == new["subject"], "Different references"
        )
        n = min(len(row["distal_arm_squared_error_m2"]) for row in (old, new))
        frames += n
        for j, row in enumerate((old, new)):
            arm[j] += math.fsum(row["distal_arm_squared_error_m2"][:n])
            foot[j] += math.fsum(x for pair in row["ankle_squared_error_m2"][:n] for x in pair) / 2
    require(frames > 0, "No common frames")
    return dict(
        conditions=len(before),
        completed=[sum(r["completed"] for r in col.values()) for col in (before, after)],
        mean_s=[mean(r["survival_s"] for r in col.values()) for col in (before, after)],
        gained=sum(not before[k]["completed"] and after[k]["completed"] for k in before),
        lost=sum(before[k]["completed"] and not after[k]["completed"] for k in before),
        matched_frames=frames,
        arm_rmse_cm=[100 * math.sqrt(x / frames) for x in arm],
        ankle_rmse_cm=[100 * math.sqrt(x / frames) for x in foot],
    )


def load(folder):
    fixed, selected = split()
    plan = read(folder / "plan.json")
    require(all(plan[k] == value for k, value in fixed.items()), "Different input plan or recordings")
    subjects = {k: row["subject"] for k, row in selected.items()}
    plan_sha = digest(folder / "plan.json")
    cases, weights, files = {}, {}, {}
    for mode in MODES:
        path = folder / (mode + ".json")
        report = read(path)
        cases[mode] = index(report, mode, subjects, plan_sha)
        files[mode] = digest(path)
        require(weights.setdefault("policy", report["policy_sha256"]) == report["policy_sha256"], "Mixed policies")
        weights[mode] = report["input_weights_sha256"]
        if mode == "pico":
            weights["forecast"] = report["pico_forecast_sha256"]
    require(weights["smpl"] == weights["pico"] and weights["five"] == weights["reconnect"], "Mixed inputs")
    if "weights" in plan:
        for name in ("policy", "smpl", "three", "five", "forecast"):
            require(weights[name] == plan["weights"][name], f"Unexpected {name} weights")
    for key in cases["smpl"]:
        require(len({rows[key]["duration_s"] for rows in cases.values()}) == 1, "Different clip durations")
    outage = cases["reconnect"].values()
    return cases, dict(
        plan=plan_sha,
        reports=files,
        weights=weights,
        disconnection=compare(cases["five"], cases["reconnect"]),
        one_ankle_frames=sum(r["one_ankle_frames"] for r in outage),
        both_missing_frames=sum(r["both_ankles_missing_frames"] for r in outage),
        trials_after_reconnection=sum(r["frames_after_reconnection"] > 0 for r in outage),
    )


def paired(baseline, candidate):
    a, old = load(baseline)
    b, new = load(candidate)
    for name in ("code", "sdk"):
        left, right = (read(folder / "plan.json").get(name) for folder in (baseline, candidate))
        if left is not None or right is not None:
            require(left == right, f"Different {name} versions")
    for tracker in ("three", "five"):
        require(old["weights"][tracker] == new["weights"][tracker], "Different 60 ms tracker weights")
    results = {}
    for mode in MODES:
        result = compare(a[mode], b[mode])
        result["by_delay_ms"] = {
            str(t): compare(*({k: v for k, v in col.items() if k[2] == t} for col in (a[mode], b[mode])))
            for t in (0, 20, 40)
        }
        result["by_clip"] = {
            clip: dict(
                subject=next(row["subject"] for k, row in a[mode].items() if k[0] == clip),
                **compare(*({k: v for k, v in col.items() if k[0] == clip} for col in (a[mode], b[mode]))),
            )
            for clip in sorted({key[0] for key in a[mode]})
        }
        results[mode] = result
    return dict(
        order=["baseline", "candidate"],
        baseline=old,
        candidate=new,
        modes=results,
        simulated_inputs=True,
        independent_test_used=False,
    )


def replay(args):
    os.environ["PM01_WORK"] = str(args.bundle.resolve())
    from pm01.paths import SDK, WORK, write
    from pm01.tracker_support_panel import run

    require(WORK == args.bundle.resolve(), "Run each bundle in a separate Python process")
    for name, expected in read(CONFIG / "sdk-blobs.json").items():
        data = (SDK / name).read_bytes()
        require(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == expected, f"Changed SDK {name}")
    fixed, selected = split()
    require(args.workers > 0 and digest(args.library) == fixed["library"], "Wrong worker count or library")
    for key, row in selected.items():
        require(digest(args.bones / row["source"]) == row["sha256"], f"Changed motion {key}")
        require(digest(args.smpl_dir / (key + ".pkl")) == fixed["smpl"][key], f"Changed SMPL {key}")
    policy = args.bundle / "controller/last.pt"
    smpl = args.bundle / "modes/smpl.pt"
    three = args.trackers / "three-point-60ms.pt"
    five = args.trackers / "five-point-60ms.pt"
    pins = dict(
        policy=digest(policy),
        smpl=digest(smpl),
        three=digest(three),
        five=digest(five),
        forecast=digest(args.pico_forecast),
    )
    plan = args.output / "plan.json"
    code = {
        name: digest(CONFIG.parent / (name + ".py"))
        for name in (
            "evaluate",
            "plant",
            "tracker_support_panel",
            "headset_reference",
            "pico_forecast",
            "smpl_stream",
            "modalities",
            "arm_tracking",
            "bones_retarget",
            "pico_recording",
            "models",
            "input_regression",
        )
    }
    from pm01.bones_retarget import G1_XML

    code.update(g1=digest(G1_XML), motions=digest(CONFIG / "motions.tsv"))
    record = dict(**fixed, weights=pins, code=code, sdk=digest(CONFIG / "sdk-blobs.json"))
    if plan.exists():
        require(read(plan) == record, "Changed inputs. Use a separate output directory.")
    else:
        require(not args.output.exists() or not any(args.output.iterdir()), "Expected an empty output directory")
        write(plan, record)
    subjects = {k: row["subject"] for k, row in selected.items()}
    for mode in MODES:
        output = args.output / (mode + ".json")
        tracker = {"three": three, "five": five, "reconnect": five}.get(mode)
        if not output.exists():
            run(
                SimpleNamespace(
                    policy=policy,
                    plan=plan,
                    split="development",
                    output=output,
                    bones=args.bones,
                    library=args.library,
                    smpl_dir=args.smpl_dir,
                    smpl=None if tracker else smpl,
                    tracker=tracker,
                    workers=args.workers,
                    measure_ankles=True,
                    smpl_lookahead=3,
                    smpl_forecast=False,
                    pico_adaptive=mode == "pico",
                    pico_forecast=args.pico_forecast if mode == "pico" else None,
                    alternating_ankle_reconnect=mode == "reconnect",
                )
            )
        report = read(output)
        index(report, mode, subjects, digest(plan))
        require(
            report["policy_sha256"] == pins["policy"]
            and report["input_weights_sha256"] == digest(tracker or smpl),
            "Different saved policy or adapter",
        )
        if mode == "pico":
            require(report["pico_forecast_sha256"] == pins["forecast"], "Different PICO forecast")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="action", required=True)
    run = tasks.add_parser("replay")
    for name in ("bundle", "trackers", "pico-forecast", "library", "bones", "smpl-dir", "output"):
        run.add_argument("--" + name, required=True, type=Path)
    run.add_argument("--workers", type=int, default=2)
    compare_runs = tasks.add_parser("compare")
    for name in ("baseline", "candidate", "output"):
        compare_runs.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.action == "replay":
        args.output.mkdir(parents=True, exist_ok=True)
        lock = os.open(args.output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            replay(args)
        finally:
            os.close(lock)
    else:
        result = paired(args.baseline, args.candidate)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
