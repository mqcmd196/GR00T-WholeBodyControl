import pytest

from pm01.paths import read, write
from pm01.roll_to_knee import CHECK
from pm01.sdk_getup_geometry import candidates, inventory, region, unused
from pm01.sdk_getup_validation import check_decision, check_panel, summarize


def source(person, split="validation", **kw):
    return dict(actor=person, split=split, key="sit__" + person, source=f"sit__{person}.csv",
                locally_available=True, declared_frames=121, mirrored=False) | kw


def test_validation_never_reads_excluded_files(tmp_path):
    cat = tmp_path / "catalog.json"
    scan = tmp_path / "scan.json"
    catalog = [source("A999"), source("A001", "test"), source("A002", "train"),
               source("A003", mirrored=True), source("A004", locally_available=False)]
    catalog.extend(source(actor) for actor in ["A217", "A475", "A500", "A501", "A305", "LAFAN_subject4"])
    write(cat, catalog)
    (tmp_path / "sit__A999.csv").write_text(
        "Frame,root_translateX,root_translateY,root_translateZ\n"
        + "".join(f"{i},0,0,{50 if i < 80 else 60}\n" for i in range(121))
    )
    inventory(cat, tmp_path, scan)
    report = read(scan)
    assert report["reviewed"] == 1
    assert candidates(catalog, report)[0][0] == catalog[0]
    report["records"][0]["cm"] = 50.1
    assert not candidates(catalog, report)
    report["records"][0]["person"] = "A217"
    with pytest.raises(ValueError):
        candidates(catalog, report)
    with pytest.raises(ValueError):
        candidates(catalog, dict(report, records=[]))


def test_reject_mixed_split_path_traversal_and_reused_recording():
    for rows in ([source("A001"), source("A001", "train")], [source("A001", source="../sit__A001.csv")]):
        with pytest.raises(ValueError):
            unused(rows)
    sources = unused([source("A001")])
    row = dict(original_key="sit__A001", subject="A001", split="validation", target_support="hip_or_torso",
               family="floor", key="selected", source_sha256="same", source="sit__A001.csv")
    check_panel([row], sources, set())
    with pytest.raises(ValueError):
        check_panel([row], sources, {"A001"})
    with pytest.raises(ValueError):
        check_panel([row, dict(row, key="other")], sources, set())
    assert region("LINK_KNEE_PITCH_L") == "knee"
    assert region("LINK_TORSO_YAW") == "chest"


def test_short_circuit_and_full_fallback_are_exclusive():
    short = dict(ranks=[[25, 36]], forecasts=1, chosen=0)
    full = dict(ranks=[[24, 36], [80, 88], [77, 80], [12, 23]], forecasts=4, chosen=1)
    check_decision(short)
    check_decision(full)
    for bad in (dict(short, chosen=2), dict(full, chosen=0), dict(short, ranks=[[24, 36]]),
                dict(full, ranks=[[25, 36]] + full["ranks"][1:])):
        with pytest.raises(ValueError):
            check_decision(bad)


def outcome(success):
    return dict(hold=dict(floor_start=True, early_peak_nonfoot_load_n={"LINK_ELBOW_PITCH_L": 12.0},
                          early_peak_nonfoot_weight_fraction=.25, source_recovered=True),
                strict_hold=success, task_hold=success, native_hold=False, tracked=False)


def cases(person, group="upper", gain=True):
    return [dict(person=person, key=person, seed=seed, group=group, primary=outcome(not gain),
                 nominal=outcome(gain), decision=dict(elapsed_s=.3, forecasts=4, chosen=1)) for seed in CHECK]


def test_two_people_both_starts_required_and_losses_block_advancement():
    good = cases("a") + cases("b")
    result = summarize(good)
    assert result["eligible"] and result["groups"]["upper"]["nominal"]["native_hold"] == 0
    assert not summarize(good[:2])["eligible"]
    assert not summarize(good + cases("c", gain=False))["eligible"]
    assert not summarize(good + cases("d", "knee", gain=False))["eligible"]
    assert not summarize(cases("a", "knee") + cases("b", "knee"))["eligible"]
    assert summarize([])["insufficient_upper_people"]
    with pytest.raises(ValueError):
        summarize(good[:-1])
    with pytest.raises(ValueError):
        summarize(good + good)


def test_infeasible_motion_is_cached_and_other_exceptions_stay_fatal(tmp_path, monkeypatch):
    from mink.exceptions import NoSolutionFound
    from pm01 import lying_recovery_references as refs
    from pm01.paths import digest
    from pm01.sdk_getup_geometry import converted

    row = source("A001")
    path = tmp_path / row["source"]
    path.write_text("original")
    task = row, digest(path), tmp_path, tmp_path, tmp_path

    def infeasible(*args, **kwargs):
        raise NoSolutionFound("daqp")

    monkeypatch.setattr(refs, "convert_one", infeasible)
    key, info, windows = converted(task)
    assert info["retarget"] == {"accepted": False, "rejection_reasons": ["ik_no_solution"]}
    assert key == row["key"] and not windows

    def broken(*args, **kwargs):
        raise RuntimeError("configuration failed")

    monkeypatch.setattr(refs, "convert_one", broken)
    assert converted(task) == (key, info, [])
    (tmp_path / "receipts" / (key + ".json")).unlink()
    with pytest.raises(RuntimeError, match="configuration failed"):
        converted(task)
    path.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        converted(task)
