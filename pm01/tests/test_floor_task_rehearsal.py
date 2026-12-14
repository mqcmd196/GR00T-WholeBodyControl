from pm01.floor_task_rehearsal import RAW, rehearse, retention


def test_requires_full_hold_for_every_planning_start_and_uses_no_scoring_starts():
    probed = []

    def simulate(key, seed):
        probed.append((key, seed))
        ok = key == "b" or (key == "a" and seed == 1)
        return dict(task_hold=ok, native_hold=False), f"initial-{seed}"

    r = rehearse([RAW, "a", "b", "d"], [1, 2], simulate)
    assert probed == [(RAW, 1), ("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    assert r["selected"] == "b" and r["qualified"]
    r = rehearse([RAW, "a"], [1, 2], simulate)
    assert r["selected"] == RAW and not r["qualified"]
    r = rehearse([RAW, "b"], [1], lambda k, s: (dict(task_hold=True), "x"))
    assert r["selected"] == RAW and r["qualified"] and len(r["attempts"]) == 1


def test_same_recordings_must_gain_on_both_seed_pairs_with_zero_lost_controls():
    groups = dict(archived=[1, 2], fresh=[3, 4])

    def row(p, s, seeds):
        return dict(
            subject=p,
            source=s,
            checks=[
                dict(
                    seed=i,
                    delay_ms=40,
                    planned=dict(task_hold=i in seeds),
                    **{m: dict(task_hold=False) for m in ("baseline", "linear", "lead", "predict")},
                )
                for i in (1, 2, 3, 4)
            ],
        )

    rs = {"a": row("p", "r1", [1, 2, 3, 4]), "b": row("q", "r2", [1, 2]), "c": row("z", "r3", [3, 4])}
    assert not retention(rs, 40, groups)["eligible"]
    rs["b"] = row("q", "r2", [1, 2, 3, 4])
    assert retention(rs, 40, groups)["eligible"]
    rs["c"]["checks"][0]["linear"]["task_hold"] = True
    assert not retention(rs, 40, groups)["eligible"]
