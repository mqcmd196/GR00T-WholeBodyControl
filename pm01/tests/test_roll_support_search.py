import numpy as np

from pm01.roll_support_search import WIDTH, Branch, frontier, segment


def test_segment_hits_command_boundary_without_overshooting():
    start = np.array([1.0, -2.0])
    target = np.array([-0.5, 3.0])
    path = segment(start, target)
    np.testing.assert_allclose(path[-1], target)
    assert (np.diff(path[:, 0]) < 0).all() and (np.diff(path[:, 1]) > 0).all()
    assert ((path - start) * (target - path) >= 0).all()


def test_contact_frontier_keeps_other_supports_and_fills_remaining_width():
    nodes = [Branch(None, None, [], i, ("arm",)) for i in range(WIDTH + 2)]
    knee = Branch(None, None, [], 100, ("knee",))
    selected = frontier([*nodes, knee])
    assert selected == [nodes[0], knee, *nodes[1 : WIDTH - 1]]
