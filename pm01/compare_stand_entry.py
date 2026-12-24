"""Compare standing starts and complete walking trials on matched standalone SDK reports."""

import argparse
from collections import Counter
import json
from pathlib import Path

from pm01.verify_recipe import require
from pm01.verify_teacher_segment import paired_changes


def passed_entry(row):
    # The SDK scores 150 control ticks. A failure on tick 150 counts as an exit.
    return row["completed"] or row["survival_s"] > 3.0


def _starts(report):
    require(
        report["student_evaluation_sha256"] is None
        and set(report["scores"]) == {"student_candidate"}
        and report["student_candidate_sha256"],
        "Use standalone student reports",
    )
    rows = {}
    for r in report["cases"]:
        require(
            r["completed"] == (r["first_failure"] is None) and r["survival_s"] > 0,
            "Inconsistent SDK termination",
        )
        if r["start"] == "official_stand":
            require(not r["completed"] or r["survival_s"] >= 3.0, "Truncated standing start")
            rows[r["clip"], r["damping"], r["delay_ms"]] = r
    return rows


def compare(clips, control, candidate):
    """Keep the initial standing phase distinct from tracking to the end of each clip."""
    result = paired_changes(clips, control, candidate)
    old, new = _starts(control), _starts(candidate)
    require(old and old.keys() == new.keys(), "Unpaired standing starts")
    sources = {r["key"]: r["source"] for r in clips}

    def counts(keys):
        def delta(success):
            return dict(
                before=sum(success(old[k]) for k in keys),
                after=sum(success(new[k]) for k in keys),
                gained=sum(success(new[k]) and not success(old[k]) for k in keys),
                lost=sum(success(old[k]) and not success(new[k]) for k in keys),
            )

        def exits(tab):
            # More than one termination condition can fire on one tick.
            return dict(
                Counter(
                    reason
                    for k in keys
                    if not passed_entry(tab[k])
                    for reason in tab[k]["first_failure"]["reasons"]
                )
            )

        return dict(
            trials=len(keys),
            entry=delta(passed_entry),
            full=delta(lambda row: row["completed"]),
            early_reasons=[exits(old), exits(new)],
        )

    result["standing"] = {}
    for label, csv in (("BONES", True), ("LAFAN_walk", False)):
        keys = [k for k in old if sources[k[0]].endswith(".csv") == csv]
        if keys:
            result["standing"][label] = dict(
                **counts(keys),
                by_delay_ms={str(t): counts([k for k in keys if k[2] == t]) for t in (0, 20, 40)},
                by_clip={c: counts([k for k in keys if k[0] == c]) for c in sorted({k[0] for k in keys})},
            )
    return result


def paired_gate(paired):
    """Do not trade a regression at one milestone for an improvement at the other."""
    require(set(paired) == {7200, 8000}, "Expected both standing milestones")
    checks = {}
    for name in ("entry", "full"):
        panels = [p["standing"]["LAFAN_walk"] for p in paired.values()]
        require(all(x["trials"] == 48 for x in panels), "Wrong standing panel")
        changes = [x[name]["after"] - x[name]["before"] for x in panels]
        checks[name] = min(changes) >= 0 and sum(changes) > 0
    return checks


def trial(folder, manifest, *, replay):
    """Bind both SDK panels to one student-only restart and its measured reset counts."""
    from pm01.pipeline import digest, read
    from pm01.stand_entry_replay import StandEntryReplay

    stage = folder if (folder / "distillation.json").is_file() else folder / "distill"
    inputs = read(stage / "distillation.json")["inputs"]
    fork = inputs["fork"]
    require(
        fork["update"] == 6400
        and fork["adam_steps"] == 76800
        and (fork["hold_ticks"], fork["walk_tick"]) == (100, 150)
        and fork["keys"] == sorted(fork["entries"])
        and inputs["updates"] == 8000
        and fork["stand_entry_replay"] is replay
        and not fork["teacher_control"]
        and fork["checkpoint_sha256"] == digest(stage / "initial.pt")
        and inputs["teacher"] == digest(stage / "teacher.pt"),
        "Wrong replay or starting weights",
    )
    require(digest(manifest) == inputs["prepared"]["data/manifest.json"], "Wrong motion manifest")
    receipt = read(stage / "complete.json")
    require(receipt["fork"] == fork and receipt["updates"] == 8000, "Missing fork completion")
    require(
        receipt["entry_sha256"] == digest(stage / "entry-8000.json")
        and receipt["checkpoint_sha256"] == digest(stage / "last.pt") == digest(stage / "update-8000.pt"),
        "Different final weights or counters",
    )
    reports, exposure = {}, {}
    previous = None
    for step in (7200, 8000):
        data = read(folder / f"sdk-{step}.json")
        require(
            data["student_candidate_sha256"] == digest(stage / f"update-{step}.pt")
            and data["library_sha256"] == inputs["prepared"]["data/validation.pkl"],
            "SDK report and student inputs disagree",
        )
        reports[step] = data
        audit = read(stage / f"entry-{step}.json")
        counts = audit["counts"]
        frames = (step - 6400) * inputs["recipe"]["num_envs"] * 24
        require(
            len(counts) == 6
            and all(
                len(row) == len(StandEntryReplay.columns)
                and all(type(n) is int and n >= 0 for n in row)
                and max(row[1:3]) <= row[0]
                for row in counts
            ),
            "Invalid reset or phase counts",
        )
        if previous is not None:
            require(
                all(b >= a for old, new in zip(previous, counts) for a, b in zip(old, new)),
                "Cumulative exposure decreased between student milestones",
            )
        previous = counts
        require(
            audit["fork"] == fork
            and audit["updates"] == step
            and audit["teacher_control_frames"] == 0
            and frames
            == audit["student_control_frames"]
            == audit["labeled_states"]
            == sum(sum(x[3:]) for x in counts)
            and audit["other_frames"] == sum(counts[0][3:])
            and audit["all_draws"] == sum(x[0] for x in counts)
            and len(fork["keys"]) == 5
            and set(audit["clips"]) == set(fork["keys"]),
            "Invalid exposure record",
        )
        require(
            bool(audit["physx"]) is replay
            and all(
                r["envs"] > 0 and 0 <= r["joints_max"] <= 1e-5 and 0 <= r["root_max"] <= 1e-5
                for r in audit["physx"]
            ),
            "Invalid stationary reset readback",
        )
        for name, row in zip(fork["keys"], counts[1:], strict=True):
            require(
                audit["clips"][name] == dict(zip(StandEntryReplay.columns, row, strict=True))
                and row[0] > 0
                and (row[0] == row[2] if replay else row[1] + row[2] <= row[0]),
                "Invalid per-walk counters",
            )
        exposure[step] = dict(
            student_frames=frames,
            physx=audit["physx"],
            all_draws=audit["all_draws"],
            **{col: sum(r[col] for r in audit["clips"].values()) for col in StandEntryReplay.columns},
        )
    # Exclude only the treatment flag, keeping the exact teacher, recipe, seed and starting optimizer.
    return {**inputs, "fork": {k: v for k, v in fork.items() if k != "stand_entry_replay"}}, reports, exposure


def compare_pair(manifest, control, candidate):
    from pm01.pipeline import read, student_decision

    left, original, base_counts = trial(control, manifest, replay=False)
    right, replacement, new_counts = trial(candidate, manifest, replay=True)
    require(left == right, "The two branches started from different inputs")
    clips = read(manifest)["clips"]
    paired = {k: compare(clips, original[k], replacement[k]) for k in original}
    checks = paired_gate(paired)
    student = dict(control=student_decision(original), entry=student_decision(replacement))
    return dict(
        paired=paired,
        standing_checks=checks,
        student=student,
        exposure=dict(control=base_counts, entry=new_counts),
        follow_up=all(checks.values()) and student["entry"]["recommend_ppo"],
        automatic_submission=False,
        independent_test_used=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "control", "candidate", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--pair",
        action="store_true",
        help="Read trial directories, check both milestones and the fixed decision rule",
    )
    args = parser.parse_args()
    result = (
        compare_pair(args.manifest, args.control, args.candidate)
        if args.pair
        else compare(
            json.loads(args.manifest.read_text())["clips"],
            json.loads(args.control.read_text()),
            json.loads(args.candidate.read_text()),
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
