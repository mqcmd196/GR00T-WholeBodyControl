from copy import deepcopy

import pytest

from pm01.compare_stand_entry import compare
from pm01.verify_teacher_segment import scores


def example():
    clips = [dict(key="train", source="train.csv", subject="t", split="train")]
    rows = []
    for clip, source in (("walk_side", "side.csv"), ("walk2", "walk2.bvh")):
        clips.append(dict(key=clip, source=source, subject="v", split="validation"))
        for start in ("reference", "official_stand"):
            for gain in ("sdk", "nominal"):
                for ms in (0, 20, 40):
                    rows.append(
                        dict(
                            clip=clip,
                            start=start,
                            damping=gain,
                            delay_ms=ms,
                            survival_s=10.0,
                            completed=True,
                            first_failure=None,
                        )
                    )
    return clips, dict(
        student_evaluation_sha256=None,
        student_candidate_sha256="old",
        library_sha256="validation",
        independent_test_used=False,
        cases=rows,
        scores=dict(student_candidate=scores(clips, rows)[0]),
    )


def test_prefix_and_completion_are_distinct():
    clips, baseline = example()
    candidate = deepcopy(baseline)
    candidate["student_candidate_sha256"] = "new"
    rows = candidate["cases"]
    rows.reverse()
    for row in rows:
        if row["start"] == "official_stand" and row["clip"] == "walk2" and row["delay_ms"] == 40:
            row.update(
                survival_s=3.0 if row["damping"] == "sdk" else 3.02,
                completed=False,
                first_failure=dict(reasons=["foot_pos_xyz"]),
            )
    candidate["scores"]["student_candidate"] = scores(clips, rows)[0]
    result = compare(clips, baseline, candidate)
    walk = result["standing"]["LAFAN_walk"]
    assert walk["entry"] == dict(before=6, after=5, gained=0, lost=1)
    assert walk["full"]["after"] == 4 and walk["full"]["lost"] == 2
    assert walk["by_delay_ms"]["40"]["early_reasons"] == [{}, {"foot_pos_xyz": 1}]
    assert walk["by_clip"]["walk2"]["trials"] == 6
    assert result["standing"]["BONES"]["full"]["after"] == 6
    assert result["groups"]["LAFAN_walk"]["after"] == 10


@pytest.mark.parametrize("bad", ["test", "checkpoint", "termination", "validation", "duplicate"])
def test_comparison_refuses_incompatible_inputs(bad):
    clips, report = example()
    other = deepcopy(report)
    if bad == "test":
        other["independent_test_used"] = True
    if bad == "checkpoint":
        other["student_evaluation_sha256"] = "paired"
    if bad == "termination":
        other["cases"][0]["first_failure"] = {"reasons": ["x"]}
    if bad == "validation":
        other["library_sha256"] = "other"
    if bad == "duplicate":
        other["cases"][0] = other["cases"][1]
    with pytest.raises(ValueError):
        compare(clips, report, other)


def test_pair_requires_improvement_without_a_counterexample_at_either_step():
    from pm01.compare_stand_entry import paired_gate

    def counts(entry, full):
        group = dict(trials=48, entry=dict(before=24, after=entry), full=dict(before=17, after=full))
        return dict(standing=dict(LAFAN_walk=group))

    assert paired_gate({7200: counts(27, 19), 8000: counts(23, 16)}) == {"entry": False, "full": False}
    assert paired_gate({7200: counts(24, 17), 8000: counts(26, 17)}) == {"entry": True, "full": False}
    assert all(paired_gate({7200: counts(24, 19), 8000: counts(25, 17)}).values())
    with pytest.raises(ValueError, match="both"):
        paired_gate({8000: counts(30, 20)})


@pytest.mark.parametrize("replay", [False, True])
def test_trial_binds_measured_counts_to_both_reports(tmp_path, replay):
    import json

    from pm01.compare_stand_entry import trial
    from pm01.pipeline import digest
    from pm01.stand_entry_replay import StandEntryReplay

    def save(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return digest(path)

    manifest = save("manifest.json", {})
    keys = [str(i) for i in range(5)]
    fork = dict(
        update=6400,
        adam_steps=76800,
        keys=keys,
        entries=dict.fromkeys(keys),
        hold_ticks=100,
        walk_tick=150,
        stand_entry_replay=replay,
        teacher_control=False,
        checkpoint_sha256=save("initial.pt", 0),
    )
    prepared = {"data/manifest.json": manifest, "data/validation.pkl": "validation"}
    inputs = dict(
        teacher=save("teacher.pt", 1), updates=8000, fork=fork, prepared=prepared, recipe=dict(num_envs=1024)
    )
    save("distillation.json", dict(inputs=inputs))
    for i, step in enumerate((7200, 8000), 1):
        frames = i * 800 * 24 * 1024
        counts = [[i * 3, i, i * 3 if replay else 0, i * 100, i * 50, i * 4] for _ in keys]
        other = frames - sum(sum(row[3:]) for row in counts)
        audit = dict(
            counts=[[i, 0, 0, 0, 0, other], *counts],
            all_draws=16 * i,
            other_frames=other,
            updates=step,
            fork=fork,
            teacher_control_frames=0,
            student_control_frames=frames,
            labeled_states=frames,
            physx=[dict(envs=1, joints_max=0, root_max=0)] if replay else [],
            clips={k: dict(zip(StandEntryReplay.columns, row)) for k, row in zip(keys, counts)},
        )
        save(f"entry-{step}.json", audit)
        checkpoint = save(f"update-{step}.pt", step)
        save(f"sdk-{step}.json", dict(student_candidate_sha256=checkpoint, library_sha256="validation"))
    save(
        "complete.json",
        dict(
            fork=fork,
            updates=8000,
            checkpoint_sha256=save("last.pt", 8000),
            entry_sha256=digest(tmp_path / "entry-8000.json"),
        ),
    )
    args = tmp_path, tmp_path / "manifest.json"
    _, _, actual = trial(*args, replay=replay)
    assert actual[8000]["zero_starts"] == (30 if replay else 0)
    data = json.loads((tmp_path / "entry-7200.json").read_text())
    data["counts"][0][0] += 10
    data["all_draws"] += 10
    save("entry-7200.json", data)
    with pytest.raises(ValueError, match="Cumulative exposure"):
        trial(*args, replay=replay)
    save("update-7200.pt", 7300)
    with pytest.raises(ValueError, match="SDK report"):
        trial(*args, replay=replay)
