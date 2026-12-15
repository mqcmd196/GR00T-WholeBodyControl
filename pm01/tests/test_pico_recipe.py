import pytest

from pm01.pico_recipe import checked_metrics, panel


def test_pico_pair_split_cannot_include_training_people_or_changed_recordings():
    rows = [
        dict(key="walk", subject="a", source="walk.csv", sha256="one", split="train"),
        dict(key="rise", subject="b", source="rise.csv", sha256="two", split="validation"),
        dict(key="lafan", subject="c", source="move.bvh", sha256="three", split="validation"),
    ]
    pairing = dict(held_subjects=["b"], subjects=["a"], held_hash_overlap=0, keys=["walk"])
    assert panel(rows, {"clips": rows}, pairing)["development"] == ["rise"]
    for corrupt in (dict(held_hash_overlap=1), dict(keys=["rise"]), dict(subjects=["b"]), dict(held_subjects=[])):
        with pytest.raises(ValueError):
            panel(rows, {"clips": rows}, pairing | corrupt)
    with pytest.raises(ValueError):
        panel(rows, {"clips": [rows[1] | {"sha256": "changed"}]}, pairing)


def test_pico_losses_are_not_cancelled_by_gains():
    cases = [dict(clip="one", damping=d, delay_ms=t, completed=t == 0)
             for d in ("nominal", "sdk") for t in (0, 20, 40)]
    base = dict(split="development", buffer_ms=60, input="simulated_pico_smpl24",
                smpl_forecast=True, independent_test_used=False, cases=cases)
    new = dict(base, pico_forecast_sha256="model", pico_adaptive=True,
               cases=[dict(r, completed=r["delay_ms"] == 40) for r in cases])
    reports = {"extrapolation": base, "adaptive": new}
    assert checked_metrics(reports, ["one"]) == dict(conditions=6, adaptive=2, extrapolation=2, gained=2, lost=2)
    for change in (dict(buffer_ms=180), dict(independent_test_used=True), dict(pico_adaptive=False),
                   dict(cases=cases[:-1]), dict(cases=cases[:-1] + cases[:1])):
        with pytest.raises(ValueError):
            checked_metrics(dict(reports, adaptive=new | change), ["one"])


def test_recipe_requires_smpl_and_all_modes(tmp_path, monkeypatch):
    import sys
    from pm01 import __main__ as entry

    taken = []
    monkeypatch.setattr(entry, "run", taken.append)
    base = ["pm01", "--work", str(tmp_path), "--lafan", "lafan1.zip", "--bones", "bones", "--pico-preview"]
    for flags in ([], ["--features", "all"]):
        monkeypatch.setattr(sys, "argv", base + flags)
        with pytest.raises(SystemExit):
            entry.main()
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    monkeypatch.setattr(sys, "argv", base + ["--features", "all", "--smpl-dir", "smpl"])
    entry.main()
    assert len(taken) == 1 and taken[0].pico_preview
