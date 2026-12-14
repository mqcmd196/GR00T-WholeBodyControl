import numpy as np

from pm01.floor_command_policy import OWN, ordered_votes


def test_votes_exclude_both_scored_person_and_source_and_count_each_person_once():
    q = np.array([0.0])
    xs = {k: np.array([float(i)]) for i, k in enumerate(("own", "alias", "a", "a2", "b", "c", "d"))}
    labels = {
        k: {"person": person, "source": src, "supported": commands}
        for k, person, src, commands in [
            ("own", "target", "other", [OWN]),
            ("alias", "another", "target-take", [OWN]),
            ("a", "p1", "1", ["left"]),
            ("a2", "p1", "2", [OWN]),
            ("b", "p2", "3", ["right"]),
            ("c", "p3", "4", ["left", "right"]),
            ("d", "p4", "5", [OWN]),
        ]
    }
    order, details = ordered_votes(q, [OWN, "right", "left"], xs, labels, "target", "target-take")
    assert [n["key"] for n in details["neighbors"]] == ["a", "b", "c"]
    assert order == ["right", "left", OWN] and details["votes"][OWN] == 0
