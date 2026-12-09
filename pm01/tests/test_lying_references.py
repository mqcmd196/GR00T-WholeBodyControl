import pytest


def test_select_subject_split_and_original_lying_takes(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.lying_recovery_references import select

    base = dict(actor="A1", split="train", take="stand_up_lying_R", mirrored=False,
                locally_available=True, key="take1", source="g1/take1.csv")
    held = {**base, "actor": "A2", "key": "held", "split": "test"}
    assert select([base, held, {**base, "key": "mirror", "mirrored": True}]) == [base]
    with pytest.raises(ValueError, match="multiple splits"):
        select([base, {**held, "actor": base["actor"]}])


def test_matching_support_requires_both_controllers_in_the_same_start(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.paths import write, digest
    from pm01.prepare_lying_teacher import matching_support

    inv, panel, teacher, ordinary, ref = [tmp_path / name for name in ("i.json", "p.json", "t", "s", "ref")]
    for f in (teacher, ordinary, ref):
        f.write_bytes(f.name.encode())
    write(inv, [dict(actor="A1", split="train", take="stand_up_lying", mirrored=False,
                     locally_available=True, key="raw", source="g1/raw.csv")])
    row = dict(key="chest_raw", original_key="raw", source="g1/raw.csv", subject="A1", split="train",
               target_support="chest", frames=[1, 51], sha256=digest(ref), path=str(ref))
    write(panel, dict(motions=[row], inventory_sha256=digest(inv)))
    cases = [dict(clip=row["key"], seed=s, delay_ms=d, damping=g, controller=m, start_frame=0,
                  switch_tick=None, floor_start=True, early_peak_nonfoot_weight_fraction=0.25,
                  early_peak_nonfoot_load_n={"LINK_TORSO_YAW": 100} if (m == "teacher") == (s == 1)
                  else {"LINK_KNEE_PITCH_L": 100})
             for s in (1, 2) for d in (0, 20, 40) for g in ("sdk", "nominal") for m in ("teacher", "sonic")]
    report = dict(split="train", teacher=digest(teacher), sonic=digest(ordinary), plan=digest(panel),
                  start_frames=[0], hold_ticks=100, cases=cases)
    assert matching_support(panel, report, inv, teacher, ordinary) == []
    for r in cases:
        if r["seed"] == 1:
            r["early_peak_nonfoot_load_n"] = {"LINK_TORSO_YAW": 100}
    assert matching_support(panel, report, inv, teacher, ordinary)[0]["paired_loaded"] == 6
    report["cases"] = cases[:-1]
    with pytest.raises(ValueError, match="complete paired trials"):
        matching_support(panel, report, inv, teacher, ordinary)


def test_extra_recording_needs_a_common_region_and_is_only_added_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.paths import digest, write
    from pm01.prepare_lying_teacher import matching_support

    inv, panel, teacher, ordinary, ref = [tmp_path / n for n in ("inventory", "panel", "t", "s", "ref")]
    for p in (teacher, ordinary, ref):
        p.write_bytes(p.name.encode())
    raw = dict(actor="A1", split="train", take="stand_up_lying", mirrored=False,
               locally_available=True, key="raw", source="g1/raw.csv")
    write(inv, [raw])
    motion = dict(key="early", original_key="raw", source=raw["source"], subject=raw["actor"], split="train",
                  target_support="chest", frames=[0, 75], path=str(ref), sha256=digest(ref))
    rows = [motion, {**motion, "key": "later", "frames": [5, 75]}]
    write(panel, dict(motions=rows, inventory_sha256=digest(inv)))
    cases = [dict(clip=r["key"], seed=s, damping=g, delay_ms=d, controller=m, start_frame=0, switch_tick=None,
                  floor_start=True, early_peak_nonfoot_weight_fraction=0.40,
                  early_peak_nonfoot_load_n={"LINK_ELBOW_END_R": 18, "LINK_ELBOW_PITCH_R": 12,
                                             "LINK_KNEE_PITCH_R": 70})
             for r in rows for s in (1, 2) for g in ("sdk", "nominal") for d in (0, 20, 40)
             for m in ("teacher", "sonic")]
    report = dict(split="train", teacher=digest(teacher), sonic=digest(ordinary), plan=digest(panel),
                  start_frames=[0], hold_ticks=100, cases=cases)
    assert matching_support(panel, report, inv, teacher, ordinary) == []
    selected = matching_support(panel, report, inv, teacher, ordinary, expand_recordings=True)
    assert [(r["key"], r["paired_regions"]) for r in selected] == [("early", {"elbow": 12})]
    for r in cases:
        if r["controller"] == "teacher":
            r["early_peak_nonfoot_load_n"] = {"LINK_ELBOW_PITCH_R": 20, "LINK_BASE": 80}
    assert matching_support(panel, report, inv, teacher, ordinary, expand_recordings=True) == []


def test_four_windows_from_one_floor_take_keep_distinct_cases(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.lying_recovery_review import compare

    clips = [f"fallAndGetUp1_subject4_floor50_{i}" for i in (600, 1905, 2220, 4035)]
    panel = dict(motions=[dict(key=k) for k in clips])
    cases = [dict(clip=k, controller="teacher", seed=0, delay_ms=20, damping="sdk", start_frame=0,
                  floor_start=True, early_peak_nonfoot_weight_fraction=0.4, early_peak_nonfoot_load_n={"LINK_BASE": 100},
                  source_recovered=True, strict_hold=True, hold_ticks=100, upright_feet_only_ticks=100,
                  max_drift_m=0.02, survival_s=4.0) for k in clips]
    report = dict(cases=cases)
    result = compare(report, panel, "teacher", report, "teacher")
    assert result["conditions"] == result["upper_body_holds"] == 4
    assert result["successful_sources"] == ["fallAndGetUp1_subject4.bvh"]


def test_regional_hold_comparison_uses_both_panels_and_matched_control(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.lying_recovery_review import improved_floor_panels

    def row(holds, delays):
        return dict(upper_body_holds=holds, successful_delays=delays,
                    regional=dict(loaded_holds=holds, holds_by_delay=dict.fromkeys(delays, 1)))

    initial = dict(bones=row(0, []), lafan=row(0, []))
    new = dict(bones=row(2, [0, 20]), lafan=row(0, []))
    assert improved_floor_panels(new, initial, initial)
    assert not improved_floor_panels(new, initial, new)
    assert not improved_floor_panels(new, initial, dict(bones=row(0, []), lafan=row(1, [20])))
    assert not improved_floor_panels(dict(bones=row(3, [0]), lafan=row(0, [])), initial, initial)


def test_floor_exercise_sources_stay_in_training_and_require_paired_regional_load(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.lying_recovery_references import select
    from pm01.prepare_floor_exercises import choose_recordings

    base = dict(actor="A1", split="train", take="crawl_idle_to_idle_001", mirrored=False,
                locally_available=True, key="training", source="g1/training.csv")
    catalog = [base, {**base, "actor": "A2", "key": "held", "split": "validation"},
               {**base, "key": "wrong_direction", "take": "idle_to_crawl_idle_001"},
               {**base, "key": "reflected", "mirrored": True}]
    assert select(catalog, "floor-exercise-train") == [base]
    assert select(catalog, "floor-exercise-validation") == [catalog[1]]
    assert select(catalog) == []
    rows = [dict(key="early", source=base["source"], frames=[4, 90], target_support="chest"),
            dict(key="late", source=base["source"], frames=[10, 90], target_support="chest")]
    cases = [dict(clip=r["key"], seed=s, damping=damp, delay_ms=dl, controller=actor, start_frame=0,
                  switch_tick=None, floor_start=True, early_peak_nonfoot_weight_fraction=.25,
                  early_peak_nonfoot_load_n={"LINK_TORSO_YAW": 100.})
             for r in rows for s in (0, 1) for damp in ("sdk", "nominal") for dl in (0, 20, 40)
             for actor in ("sonic", "teacher")]
    assert [r["key"] for r in choose_recordings(rows, cases, [0, 1])] == ["early"]
    for case in cases:
        if case["controller"] == "teacher" and case["seed"] == 0:
            case["early_peak_nonfoot_load_n"] = {"LINK_TORSO_YAW": 10., "LINK_KNEE_PITCH_L": 90.}
    assert choose_recordings(rows, cases, [0, 1]) == []
    with pytest.raises(ValueError, match="Missing matched starts"):
        choose_recordings(rows, cases[1:], [0, 1])
