import pytest


def test_gate_requires_different_people_pairing_and_delay_retention(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_approach_command import DELAYS, SEEDS, summarize

    def group(source, subject, before, after):
        def cases(mask):
            return [
                dict(
                    seed=s,
                    delay_ms=d,
                    strict_hold=ok,
                    floor_start=True,
                    early_peak_nonfoot_weight_fraction=0.2,
                    early_peak_nonfoot_load_n={"LINK_BASE": 50.0},
                )
                for (s, d), ok in zip(((s, d) for s in SEEDS for d in DELAYS), mask, strict=True)
            ]

        return dict(
            source=source,
            subject=subject,
            geometry={"rejected_tick": None},
            abrupt=cases(before),
            approach=cases(after),
        )

    rows = [group(str(i), person, [False, True] * 2, [True] * 4) for i, person in enumerate(("A", "A"))]
    assert not summarize(rows)["eligible_for_validation"]
    rows[1]["subject"] = "B"
    assert summarize(rows)["eligible_for_validation"]
    rows.append(group("other", "C", [False, True] * 2, [False] * 4))
    assert not summarize(rows)["eligible_for_validation"]
    rows[0]["approach"].pop()
    with pytest.raises(ValueError, match="paired"):
        summarize(rows)
