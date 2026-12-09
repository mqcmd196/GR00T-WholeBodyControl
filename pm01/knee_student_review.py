"""Compare a SONIC student's knee rises and ordinary motion tracking in the official SDK."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import joblib
import torch

from pm01.floor_stand_handoff import run as stand_handoff
from pm01.paths import digest, read, write
from pm01.teacher_validation import case_key, score_policy


def export_selected(work, evaluation, output):
    """Export the assessed robot-reference student as eager and traced SIM controllers."""
    from pm01.modalities import load_actor
    from pm01.validation import export_robot_reference

    report = read(evaluation)
    step = report["selected"]
    if not report["passes"] or step is None or step not in report["eligible"]:
        raise ValueError("No student passed the knee and ordinary motion checks")
    checkpoint = work / f"distill/update-{step}.pt"
    expected = report["milestones"][str(step)]["sha256"]
    if (
        expected != read(work / "distill/complete.json")["checkpoints"][str(step)]
        or digest(checkpoint) != expected
    ):
        raise ValueError("Selected weights differ from the measured checkpoint")
    selection = dict(update=step, checkpoint_sha256=expected, evaluation_sha256=digest(evaluation))
    eager = "last.pt"
    traced = "robot-reference.torchscript.pt"
    if output.exists():
        if not all((output / name).is_file() for name in ("selection.json", eager, traced)):
            raise FileExistsError(f"Incomplete controller at {output}")
        receipt = read(output / "selection.json")
        if (
            receipt["selection"] != selection
            or digest(output / eager) != expected
            or digest(output / traced) != receipt["torchscript_sha256"]
        ):
            raise FileExistsError(f"Incompatible controller at {output}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "controller"
        bundle.mkdir()
        shutil.copyfile(checkpoint, bundle / eager)
        if digest(bundle / eager) != expected:
            raise ValueError("Checkpoint changed while copying")
        export_robot_reference(load_actor(bundle / eager), bundle / traced)
        write(bundle / "selection.json", dict(selection=selection, torchscript_sha256=digest(bundle / traced)))
        bundle.rename(output)


def holds(panel, policy, teacher, seeds, split, output):
    expected = {
        (r["key"], seed, drive, ms)
        for r in read(panel)["motions"]
        if r["split"] == split
        for seed in seeds
        for drive in ("sdk", "nominal")
        for ms in (0, 20, 40)
    }
    if not expected:
        raise ValueError("Empty floor panel")
    if not output.exists():
        stand_handoff(
            SimpleNamespace(
                plan=panel,
                sonic=policy,
                teacher=teacher,
                seeds=seeds,
                split=split,
                controllers=["sonic"],
                output=output,
            )
        )
    doc = read(output)
    if (doc["plan"], doc["sonic"], doc["teacher"], doc["split"], doc["start_frames"]) != (
        digest(panel),
        digest(policy),
        digest(teacher),
        split,
        [0],
    ):
        raise ValueError("Stale floor evaluation")
    rows = doc["cases"]
    if (
        len(rows) != len(expected)
        or {(r["clip"], r["seed"], r["damping"], r["delay_ms"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete floor evaluation")
    if any(r["controller"] != "sonic" or r["switch_tick"] is not None for r in rows):
        raise ValueError("The student must supply every action")
    good = [r for r in rows if r["strict_hold"]]
    if any(
        not r["floor_start"]
        or not r["source_recovered"]
        or r["hold_ticks"] != 100
        or r["upright_feet_only_ticks"] != 100
        or r["max_drift_m"] > 0.2
        for r in good
    ):
        raise ValueError("Invalid two-second hold")
    people = {r["key"]: r.get("subject") for r in read(panel)["motions"]}
    return dict(
        n=len(rows),
        floor=sum(r["floor_start"] for r in rows),
        rises=sum(r["source_recovered"] for r in rows),
        holds=len(good),
        people=sorted({people[r["clip"]] for r in good if people[r["clip"]]}),
        delays=sorted({r["delay_ms"] for r in good}),
        file=str(output),
        sha256=digest(output),
    )


def tracking(policy, library, catalog, output):
    clips = joblib.load(library)
    sources = {r["key"]: r["source"] for r in read(catalog)["clips"] if r["split"] == "validation"}
    if set(sources) != set(clips):
        raise ValueError("The retention library must be the validation split")
    ids = dict(policy=digest(policy), library=digest(library), catalog=digest(catalog))
    if not output.exists():
        rows = score_policy(policy, clips, student=True)
        write(output, dict(**ids, cases=rows))
    rec = read(output)
    if not all(rec[k] == v for k, v in ids.items()):
        raise ValueError("Stale retention evaluation")
    rows = rec["cases"]
    expected = {
        (key, start, gain, ms)
        for key in clips
        for start in (("reference", "official_stand") if key.startswith("walk") else ("reference",))
        for gain in ("nominal", "sdk")
        for ms in (0, 20, 40)
    }
    if len(rows) != len(expected) or {case_key(r) for r in rows} != expected:
        raise ValueError("Incomplete retention evaluation")
    groups = {}
    for r in rows:
        key = r["clip"]
        population = (
            "BONES"
            if sources[key].endswith(".csv")
            else ("LAFAN_walk" if key.startswith("walk") else "LAFAN_other")
        )
        for name in ["all", population, r["start"]]:
            groups.setdefault(name, []).append(r)
    return {
        k: dict(
            n=len(v), completed=sum(r["completed"] for r in v), mean_s=sum(r["survival_s"] for r in v) / len(v)
        )
        for k, v in groups.items()
    }


def review_running(work, output, bundle):
    """Score the selected and final students on the same running reference used for retention."""
    from pm01.run_course import prepare_course

    reference = bundle / "references/run-2p2.npz"
    training = read(work / "running_reference.json")
    reference_hash = digest(reference)
    if reference_hash != training["source_sha256"]:
        raise ValueError("The command bundle and training run used different running references")
    evaluation = read(output / "evaluation.json")
    complete = read(work / "distill/complete.json")
    last = complete["updates"]
    selected = evaluation["selected"]
    results = {}
    for step in sorted({last, selected or last}):
        checkpoint = work / f"distill/update-{step}.pt"
        sha = digest(checkpoint)
        if sha != complete["checkpoints"][str(step)] or sha != evaluation["milestones"][str(step)]["sha256"]:
            raise ValueError("Running and knee evaluations need the same student checkpoint")
        folder = output / f"speed-{step}"
        folder.mkdir(exist_ok=True)
        prepare_course(bundle, checkpoint, reference, folder / "course.json")
        audit = folder / f"course-audit-{sha[:12]}-{reference_hash[:12]}"
        baseline = read(audit / "baseline.json")
        actual = {(r["damping"], r["delay_ms"]) for r in baseline["cases"]}
        expected = {(d, ms) for d in ("nominal", "sdk") for ms in (0, 20, 40)}
        if (
            baseline["policy_sha256"] != sha
            or baseline["packed_reference_sha256"] != reference_hash
            or len(baseline["cases"]) != 6
            or actual != expected
        ):
            raise ValueError("Incomplete or mismatched running evaluation")
        decision = read(audit / "decision.json")
        results[step] = dict(
            sustained=sum(r["completed"] and r["sustained_2mps"] for r in baseline["cases"]),
            conditions=6,
            perturbed_passed=decision.get("passed", 0),
            perturbed_evaluated=decision.get("conditions", 0),
            accepted=decision["accepted"],
            baseline_sha256=digest(audit / "baseline.json"),
            decision_sha256=digest(audit / "decision.json"),
        )
    write(
        output / "running-evaluation.json",
        dict(
            selected=selected,
            final=last,
            training_reference_sha256=reference_hash,
            checkpoints=results,
        ),
    )


def review(a):
    w = a.work
    p = w / "inputs/sonic.pt"
    t = w / "inputs/teacher.pt"
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    base = holds(a.knees, p, t, [0, 271946], "validation", out / "knees-parent.json")
    plan = read(w / "knee_distillation.json")
    final = read(w / "distill/complete.json")
    raw = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
    history = {}
    labels = set(plan["knee_keys"])
    for step in plan["steps"]:
        path = w / f"distill/update-{step}.pt"
        if digest(path) != final["checkpoints"][str(step)]:
            raise ValueError("Changed student weights")
        activity = read(w / f"distill/activity-{step}.json")
        if set(activity["keys"]) != labels or min(activity["draws"]) <= 0 or min(activity["frames"]) <= 0:
            raise ValueError("Every training group needs sampled motions and action labels")
        if sum(activity["frames"]) != sum(activity["label_frames"].values()) or not activity["physics"]:
            raise ValueError("Missing action frames or physical reset checks")
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if state["updates"] != step or state["policy"].keys() != raw["policy"].keys():
            raise ValueError("Unexpected SONIC checkpoint")
        changed = sorted(k for k, v in state["policy"].items() if not torch.equal(v, raw["policy"][k]))
        if changed != sorted(
            f"actor_module.decoders.g1_dyn.module.{i}.{name}" for i in (10, 12) for name in ("weight", "bias")
        ):
            raise ValueError("Unexpected decoder update scope")
        torch.testing.assert_close(state.get("arm_tracking"), raw.get("arm_tracking"), rtol=0, atol=0)
        h = holds(a.knees, path, t, [0, 271946], "validation", out / f"knees-{step}.json")
        history[step] = dict(
            hold=h,
            changed=changed,
            sha256=digest(path),
            knee_frames=sum(activity["frames"][1:]),
            retention_frames=activity["frames"][0],
        )
        write(out / "milestones.json", history)
    eligible = [
        i
        for i, h in history.items()
        if h["hold"]["holds"] > base["holds"] and len(h["hold"]["people"]) >= 2 and len(h["hold"]["delays"]) >= 2
    ]
    selected = max(eligible, key=lambda i: (history[i]["hold"]["holds"], -i)) if len(eligible) >= 2 else None
    last = plan["steps"][-1]
    parent_tracking = tracking(p, a.library, a.catalog, out / "tracking-parent.json")
    results = {}
    for i in sorted({last, selected or last}):
        ck = w / f"distill/update-{i}.pt"
        results[i] = dict(
            knee_train=holds(a.train, ck, t, [0, 267803], "train", out / f"train-{i}.json"),
            floor=holds(a.floor, ck, t, [0, 913520, 861103], "validation", out / f"floor-{i}.json"),
            tracking=tracking(ck, a.library, a.catalog, out / f"tracking-{i}.json"),
        )
    passed = selected is not None and all(
        results[selected]["tracking"][g]["completed"] >= parent_tracking[g]["completed"]
        for g in ("BONES", "LAFAN_walk", "LAFAN_other", "official_stand")
    )
    write(
        out / "evaluation.json",
        dict(
            knee_parent=base,
            milestones=history,
            eligible=eligible,
            selected=selected,
            parent_tracking=parent_tracking,
            checked=results,
            passes=passed,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "knees", "train", "floor", "library", "catalog", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--export-controller", type=Path, help="Publish the passing SDK robot-reference student here"
    )
    parser.add_argument(
        "--command-bundle", type=Path, help="Score a running-retention trial on its command bundle"
    )
    args = parser.parse_args()
    review(args)
    if args.command_bundle:
        review_running(args.work, args.output, args.command_bundle)
    if args.export_controller:
        export_selected(args.work, args.output / "evaluation.json", args.export_controller)
