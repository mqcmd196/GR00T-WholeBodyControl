"""Check a finished PM01 recipe without running training, inference or wandb.init."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


class StaleEvaluation(ValueError):
    """A fresh evaluation is needed for changed weights, export or report."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_files(root, hashes, expected):
    from pm01.paths import digest

    require(set(hashes) == set(expected), f"Unexpected file list in {root}")
    for name, sha in hashes.items():
        path = root / name
        require(path.is_file() and not path.is_symlink() and digest(path) == sha, f"Changed artifact {path}")


def panel(rows, keys):
    """Require exactly one observation per damping and delay for every start."""
    starts = {tuple(row[k] for k in keys) for row in rows}
    expected = {(s, d, t) for s in starts for d in ("nominal", "sdk") for t in (0, 20, 40)}
    actual = {(tuple(r[k] for k in keys), r["damping"], r["delay_ms"]) for r in rows}
    require(expected and actual == expected and len(rows) == len(expected), "Missing or duplicate SDK conditions")
    return starts


def check_split(clips, cases):
    by_key = {r["key"]: r for r in clips}
    require(len(by_key) == len(clips), "Duplicate motion keys")
    require({r["split"] for r in clips} == {"train", "validation"}, "Unexpected motion split")
    people = {r["subject"] for r in clips if r["split"] == "train"}
    held = {r["key"] for r in clips if r["split"] == "validation"}
    require(people.isdisjoint(by_key[k]["subject"] for k in held), "Training and validation subjects overlap")
    expected = {(k, "reference") for k in held} | {(k, "official_stand") for k in held if k.startswith("walk")}
    require(expected == {(r["clip"], r["start"]) for r in cases}, "Incomplete validation coverage")
    return dict(train=len(clips) - len(held), validation=len(held))


def verified_distillation(work, report_path):
    """Bind an existing standalone SDK report to the exact student and validation library."""
    from pm01.paths import digest, read
    from pm01.verify_teacher_segment import scores

    require(not (work / "finetune").exists(), "Use a separate work directory without PPO results")
    prepared = read(work / "prepared.json")
    for name in ("data/manifest.json", "data/validation.pkl"):
        require(digest(work / name) == prepared[name], f"Changed input {name}")
    raw = report_path.read_bytes()
    report = json.loads(raw)
    require(
        report["independent_test_used"] is False
        and report["student_evaluation_sha256"] is None
        and set(report["scores"]) == {"student_candidate"},
        "Expected a standalone validation report",
    )
    require(report["library_sha256"] == prepared["data/validation.pkl"], "Wrong SDK validation library")
    require(report["student_candidate_sha256"] == digest(work / "distill/last.pt"), "Wrong distilled weights")
    clips = read(work / "data/manifest.json")["clips"]
    measured, _ = scores(clips, report["cases"])
    require(measured == report["scores"]["student_candidate"], "Wrong standalone SDK scores")
    return raw, report


def selection(work, *, distilled_only=False):
    """Verify the selection, its declared candidate set and the resulting export."""
    from pm01.paths import digest, read

    out = work / "evaluation"
    record = read(out / "complete.json")
    report = read(out / "results.json")
    if record["results_sha256"] != digest(out / "results.json"):
        raise StaleEvaluation("Changed evaluation report")
    if report["export_sha256"] != digest(out / "pm01.pt"):
        raise StaleEvaluation("Changed export")
    candidates = report["validation"]
    order = ("distill",) if distilled_only else ("distill", "finetune")
    require(report.get("finetune_skipped", False) is distilled_only, "Different evaluation stages")
    if distilled_only:
        source = out / "distill-sdk.json"
        require(digest(source) == report["standalone_sha256"], "Changed standalone report")
        _, original = verified_distillation(work, source)
        require(candidates["distill"]["cases"] == original["cases"], "Changed standalone cases")
    require(
        report["independent_test_used"] is False and set(candidates) == set(order), "Unexpected selection data"
    )
    starts = {}
    for stage in order:
        item = candidates[stage]
        if digest(work / stage / "last.pt") != item["checkpoint_sha256"]:
            raise StaleEvaluation(f"Changed {stage} checkpoint")
        rows = item["cases"]
        starts[stage] = panel(rows, ("clip", "start"))
        completed, survival = item["score"]
        require(
            completed == sum(r["completed"] for r in rows)
            and math.isclose(survival, math.fsum(r["survival_s"] for r in rows) / len(rows)),
            f"Wrong validation score for {stage}",
        )
    if not distilled_only:
        require(starts["distill"] == starts["finetune"], "Unpaired candidate starts")
    winner = max(order, key=lambda k: candidates[k]["score"])
    require(record["selected"] == report["selected"] == winner, "Inconsistent validation selection")
    return winner, candidates


def check_pico(root, policy, adapter, pairs, library):
    from pm01.paths import digest, read
    from pm01.pico_recipe import checked_metrics

    saved = read(root / "complete.json")
    plan = read(root / "plan.json")
    source = plan["source"]
    require(
        saved["independent_test_used"] is False
        and saved["plan"] == digest(root / "plan.json")
        and (source["policy"], source["adapter"], source["pairs"], source["library"])
        == (policy, adapter, pairs, library),
        "PICO inputs changed",
    )
    check_files(
        root,
        saved["files"],
        {"predictor/forecast.npz", "predictor/training.json", "adaptive.json", "extrapolation.json"},
    )
    fit = read(root / "predictor/training.json")
    require(
        set(fit["recordings"]).isdisjoint(plan["development"])
        and all(source["smpl"].get(k) == v for k, v in fit["recordings"].items()),
        "PICO training and validation inputs do not match the plan",
    )
    require(
        fit["reserve"] == saved["plan"]
        and fit["paired_manifest"] == pairs
        and not fit["held_hash_overlap"]
        and fit["weights"] == saved["files"]["predictor/forecast.npz"],
        "PICO fit mismatch",
    )
    reports = {k: read(root / (k + ".json")) for k in ("adaptive", "extrapolation")}
    for result in reports.values():
        require(
            (result["policy_sha256"], result["input_weights_sha256"], result["plan_sha256"])
            == (policy, adapter, saved["plan"]),
            "PICO evaluation mismatch",
        )
    require(reports["adaptive"]["pico_forecast_sha256"] == fit["weights"], "Wrong PICO predictor")
    matched = set(plan["development"]) & source["smpl"].keys()
    metrics = checked_metrics(reports, matched)
    metrics.update(
        frames=fit["frames"],
        people=fit["people"],
        matched=len(matched),
        missing=len(plan["development"]) - len(matched),
    )
    require(metrics == saved["metrics"], "Wrong PICO scores")
    return saved


def check_modes(work, policy, smoke, pico, urls, downloads):
    from pm01.paths import digest, read

    root = work / "modes"
    saved = read(root / "complete.json")
    names = dict(
        tracker_reference="headset-reference.pt",
        five_point_reference="five-point-reference.pt",
        validation="validation.json",
        planner_walk="walk.json",
        planner_run="run.json",
        walking_hand="walking_hand.json",
    )
    if pico:
        names["pico_60ms"] = "pico-60ms/complete.json"
    require(saved["controller"] == policy, "Wrong mode controller")
    check_files(root, {name: saved[key] for key, name in names.items()}, names.values())
    clips = read(work / "data/manifest.json")["clips"]
    train = {r["key"] for r in clips if r["split"] == "train"}
    validation = {r["key"]: r["subject"] for r in clips if r["split"] == "validation"}
    adapters = {}
    for mode in ("smpl", "vr", "headset"):
        item = read(root / (mode + ".json"))
        adapters[mode] = digest(root / (mode + ".pt"))
        updates = 2 if smoke else (2200 if mode == "headset" else 2400)
        require(
            (item["controller"], item["mode"], item["adapter"], item["updates"])
            == (policy, mode, adapters[mode], updates),
            f"Invalid {mode} adapter",
        )
        require(item["train_keys"] and set(item["train_keys"]) <= train, f"Unexpected {mode} training clips")
        urls[mode] = item["wandb_url"]
    head = read(root / "headset-reference.json")
    five = read(root / "five-point-reference.json")
    require(
        head["weights_sha256"] == saved["tracker_reference"] == five["parent"]
        and five["weights_sha256"] == saved["five_point_reference"]
        and head["source_sha256"] == digest(work / "data/train.pkl")
        and (head["steps"], five["steps"]) == ((2, 2) if smoke else (14000, 7000))
        and any(digest(p) == five["pairs_sha256"] for p in root.glob("tracker-pairs-*/manifest.json")),
        "Tracker reference ancestry mismatch",
    )
    urls.update({"headset-reference": head["wandb"], "five-point-reference": five["wandb"]})
    report = read(root / "validation.json")
    require(
        report["independent_test_used"] is False
        and report["virtual_vr"]
        and report["policy_sha256"] == policy
        and report["tracker_sha256"]["headset"] == adapters["headset"]
        and report["tracker_reference_sha256"] == saved["tracker_reference"]
        and report["ankle_reference_sha256"] == saved["five_point_reference"],
        "Mode evaluation mismatch",
    )
    types = {
        "robot",
        "smpl_public",
        "smpl_aligned",
        "vr_public",
        "vr_aligned",
        "vr_headset",
        "headset",
        "headset_reference",
        "ankle_reference",
    }
    require(set(report["summary"]) == types and all(r["mode"] in types for r in report["cases"]), "Wrong modes")
    require(
        all(r["clip"] in validation and validation[r["clip"]] == r["subject"] for r in report["cases"]),
        "A mode was evaluated outside the validation split",
    )
    pairs = panel(report["cases"], ("mode", "clip"))
    robot_clips = {key for mode, key in pairs if mode == "robot"}
    missing = set(report["unavailable_smpl_keys"])
    require(missing <= robot_clips, "Unrecognized missing SMPL recordings")
    for mode, scores in report["summary"].items():
        rows = [r for r in report["cases"] if r["mode"] == mode]
        expected = robot_clips - missing if mode.startswith("smpl_") else robot_clips
        require(
            {r["clip"] for r in rows} == expected
            and len(rows) == scores["conditions"]
            and sum(r["completed"] for r in rows) == scores["completed"]
            and (
                math.isclose(math.fsum(r["survival_s"] for r in rows) / len(rows), scores["mean_s"])
                if rows
                else scores["mean_s"] is None
            ),
            f"Missing or inconsistent {mode} results",
        )
    urls["modes"] = report["wandb_url"]
    downloads["modes"] = (root, ["validation.json"])
    result = dict(validation=report["summary"])
    for name, speed in (("walk", 0.8), ("run", 2.2)):
        sim = read(root / (name + ".json"))
        require(
            sim["policy_sha256"] == policy and sim["mode"] == "planner" and sim["commands"] == [[10, speed, 0, 0]],
            f"Wrong {name} command",
        )
        panel(sim["cases"], ())
        result[name] = dict(completed=sum(r["completed"] for r in sim["cases"]), conditions=len(sim["cases"]))
    hand = read(root / "walking_hand.json")
    require(
        hand["policy"] == policy
        and hand["adapter"] == adapters["headset"]
        and hand["hands"] == "position"
        and sorted(r["delay_ms"] for r in hand["cases"]) == [0, 20, 40],
        "Walking hand mismatch",
    )
    urls["walking_hand"] = hand["wandb"]
    downloads["walking_hand"] = (root, ["walking_hand.json"])
    if pico:
        path = root / "pico-60ms"
        receipt = check_pico(
            path, policy, adapters["smpl"], five["pairs_sha256"], digest(work / "data/validation.pkl")
        )
        urls["pico"] = receipt["wandb"]
        downloads["pico"] = (path, receipt["files"])
        result["pico"] = receipt["metrics"]
    return result


def check_arm(work, output, policy, all_modes):
    from pm01.paths import digest, read

    bundle = read(output / "manifest.json")
    require(bundle["parent_sha256"] == policy and bundle["arm_height_gain"] == 0.65, "Wrong arm parent or gain")
    expected = {"controller/last.pt", "controller/robot-reference.torchscript.pt"}
    modes = bundle["source_adapters"]
    require(set(modes) <= {"smpl", "headset", "vr"} and (not all_modes or len(modes) == 3), "Wrong arm adapters")
    for mode, sha in modes.items():
        name = f"modes/{mode}.pt"
        require(digest(work / name) == sha, f"Wrong arm source {mode}")
        expected.add(name)
    extra = bundle.get("motion_inputs", {})
    refs = {"modes/headset-reference.pt", "modes/five-point-reference.pt"}
    require(
        set(extra) <= refs | {"references/run-2p2.npz"} and (not all_modes or refs <= set(extra)),
        "Wrong arm references",
    )
    for name, sha in extra.items():
        src = work / name if name in refs else work / "speed_teacher/run-2p2.npz"
        require(digest(src) == sha == bundle["sha256"].get(name), f"Wrong arm input {name}")
        expected.add(name)
    check_files(output, bundle["sha256"], expected)
    return dict(files=len(expected), manifest=digest(output / "manifest.json"))


def readback(api, group, urls, downloads, updates, *, expected_summaries=None):
    from pm01.paths import digest

    runs = {}
    for name, url in urls.items():
        require(url, f"Missing W&B URL for {name}")
        parts = urlsplit(url).path.strip("/").split("/")
        require(len(parts) == 4 and parts[2] == "runs", f"Invalid W&B URL for {name}")
        path = "/".join([parts[0], parts[1], parts[3]])
        require(path not in runs, "Duplicate W&B run")
        run = api.run(path)
        legacy = name in ("headset-reference", "five-point-reference") and not run.group
        require(run.state == "finished" and (run.group == group or legacy), f"Wrong W&B state or group for {name}")
        if name in updates:
            require(run.summary.get("update") == updates[name], f"Wrong W&B update count for {name}")
        for key, expected in (expected_summaries or {}).get(name, {}).items():
            actual = run.summary.get(key)
            require(actual == expected, f"W&B {name}/{key} expected {expected!r}, got {actual!r}")
        runs[path] = dict(stage=name, group=run.group, state=run.state)
        if name in downloads:
            base, files = downloads[name]
            with TemporaryDirectory() as temp:
                for file in files:
                    with run.file(file).download(root=temp, replace=True) as stream:
                        require(digest(Path(stream.name)) == digest(base / file), f"W&B differs for {name}/{file}")
    return runs


def verify(work, all_modes=False, pico=False, arm=None, api=None, *, distilled_only=False):
    from pm01.paths import digest, read
    from pm01.sources import G1_REV, G1_SHA

    require(all_modes or not pico, "PICO verification requires all modes")
    recipe = read(work / "recipe.json")
    settings = recipe["settings"]
    require(
        ("teacher_selection_sha256" in recipe) == (work / "teacher/selection.json").exists(),
        "Inconsistent teacher selection and recipe",
    )
    prepared = read(work / "prepared.json")
    check_files(
        work, prepared, {"data/train.pkl", "data/validation.pkl", "data/manifest.json", "assets/g1_policy.pt"}
    )
    sources = read(work / "assets/sources.json")
    require(
        sources["g1"] == G1_REV and settings["g1_sha256"] == sources["checkpoint_sha256"] == G1_SHA,
        "Wrong public G1 source",
    )
    urls = {}
    result = dict(
        profile=settings["profile"],
        backend=settings["backend"],
        group=recipe["group"],
        updates=settings["updates"],
        checkpoints={},
        urls=urls,
    )
    winner, candidates = selection(work, distilled_only=distilled_only)
    if distilled_only:
        result["skipped_stages"] = ["finetune"]
        result["updates"] = {**settings["updates"], "finetune": 0}
    clips = read(work / "data/manifest.json")["clips"]
    result["clips"] = check_split(clips, candidates[winner]["cases"])
    for stage in ("teacher", *candidates):
        folder = work / stage
        if stage == "teacher" and "teacher_selection_sha256" in recipe:
            from pm01.select_teacher import check_selection

            selected = check_selection(work, recipe)
            result["teacher_selection"] = selected
            result["checkpoints"]["teacher"] = selected["checkpoint_sha256"]
            if api is not None:
                scores = read(folder / "validation.json")["scores"]["teacher"]
                result["source_wandb"] = readback(
                    api,
                    selected["source_group"],
                    {"training": selected["source_wandb"], "validation": selected["validation_wandb"]},
                    {},
                    {"training": selected["trained"]},
                    expected_summaries={
                        "validation": {f"teacher/{k}/completed": row["completed"] for k, row in scores.items()}
                    },
                )
            continue
        receipt = read(folder / "complete.json")
        count = settings["updates"][stage]
        require(count > 0 and receipt["updates"] == count, f"Incomplete {stage}")
        if settings["backend"] == "sdk":
            progress = read(folder / "progress.json")
            require(
                receipt["backend"] == "sdk"
                and progress["updates"] == count
                and progress["rollout_frames"] == count * receipt["rollout"] * settings["num_envs"],
                f"Inconsistent SDK progress for {stage}",
            )
        urls[stage] = receipt["wandb_url"]
        result["checkpoints"][stage] = (
            digest(folder / "last.pt") if stage == "teacher" else candidates[stage]["checkpoint_sha256"]
        )
    result.update(selected=winner, scores={k: v["score"] for k, v in candidates.items()})
    policy = result["checkpoints"][winner]
    urls["evaluation"] = read(work / "evaluation/complete.json")["url"]
    downloads = {"evaluation": (work / "evaluation", ["results.json"])}
    if distilled_only:
        downloads["evaluation"][1].append("distill-sdk.json")
    if all_modes:
        result["modes"] = check_modes(work, policy, settings["profile"] == "smoke", pico, urls, downloads)
    if arm:
        result["arm"] = check_arm(work, arm, policy, all_modes)
    if api is not None:
        updates = settings["updates"] if settings["backend"] == "sdk" else {}
        result["wandb"] = readback(api, recipe["group"], urls, downloads, updates)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--features", choices=("robot", "all"), default="robot")
    parser.add_argument("--pico-preview", action="store_true")
    parser.add_argument("--distilled-only", action="store_true", help="Verify an explicit integration without PPO")
    parser.add_argument("--arm-height-output", type=Path)
    parser.add_argument(
        "--wandb", action="store_true", help="Read back recorded runs and compare uploaded reports"
    )
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    api = None
    if args.wandb:
        import wandb

        api = wandb.Api(timeout=60)
    result = verify(
        args.work, args.features == "all", args.pico_preview, args.arm_height_output, api,
        distilled_only=args.distilled_only,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
