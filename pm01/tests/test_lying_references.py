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
