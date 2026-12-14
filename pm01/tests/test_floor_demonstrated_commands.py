from pm01.floor_demonstrated_commands import summarize, training_cohort
from pm01.floor_pose_transfer import DELAYS, SEEDS


def test_training_sources_and_both_sides_of_demonstration_are_disjoint():
    def row(key, subject, source, first):
        return dict(key=key, subject=subject, source=source, frames=(first, first + 10), split="train")

    rows = [
        row("later", "C", "c", 10),
        row("first", "C", "c", 2),
        row("unmeasured", "D", "d2", 0),
        row("same_donor", "A", "a2", 0),
        row("same_recipient", "B", "b2", 0),
        row("alias", "C", "a", 0),
        row("mirror_copy", "C", "c", 0),
    ]
    example = dict(subject="B", donor_subject="A", source="b", donor_source="a")
    result = training_cohort(rows, {x["key"] for x in rows if x["key"] != "unmeasured"}, [example])
    assert [r["key"] for r in result] == ["first"]


def test_offline_witnesses_do_not_count_as_executable_command_successes():
    def case(seed, ms, held):
        return dict(
            seed=seed,
            delay_ms=ms,
            strict_hold=held,
            floor_start=True,
            early_peak_nonfoot_load_n={"LINK_ELBOW_END_L": 100.0},
            early_peak_nonfoot_weight_fraction=0.5,
        )

    def record(person, own, chosen):
        routes = [
            dict(original=case(s, ms, own), executed=case(s, ms, chosen), control_same_command=case(s, ms, False))
            for s in SEEDS
            for ms in DELAYS
        ]
        return dict(
            subject=person,
            key=person,
            source=person,
            routes=routes,
            scans={"witness": [case(s, ms, True) for s in SEEDS for ms in DELAYS]},
        )

    a, b = record("p1", False, True), record("p2", False, False)
    report = summarize([a, b])
    assert len(report["train_witnesses"]) == 2 and not report["eligible_for_command_validation"]
    assert summarize([a, record("p2", False, True)])["eligible_for_command_validation"]
    assert not summarize([a, record("p2", False, True), record("p3", True, False)])[
        "eligible_for_command_validation"
    ]
