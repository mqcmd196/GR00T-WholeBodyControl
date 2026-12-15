import numpy as np
import pytest

from pm01.sdk_getup_start_selector import WIDTH, StartSelector


def test_commit_uses_all_equidistant_starts_and_primary_tie_order():
    x = np.zeros((10, WIDTH))
    x[:9, 0] = np.arange(9) % 2 * 2 - 1
    x[9, 0] = 20
    labels = np.zeros((10, 4))
    labels[:5, 2:] = 1
    labels[5:9, 0] = 1
    model = StartSelector(x, labels)
    chosen, scores, neighbors = model.predict(np.zeros(WIDTH))
    assert neighbors == list(range(9))
    np.testing.assert_allclose(scores, [4 / 9, 0, 5 / 9, 5 / 9])
    assert chosen == 2
    chosen, scores, neighbors = model.predict(x[9])
    assert neighbors == [9] and scores == [0] * 4 and chosen == 0


def test_selector_rejects_missing_physical_outcomes():
    with pytest.raises(ValueError, match="four teachers"):
        StartSelector(np.zeros((9, WIDTH)), np.zeros((9, 3)))
