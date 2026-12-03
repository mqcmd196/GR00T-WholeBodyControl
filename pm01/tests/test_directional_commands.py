import os

import numpy as np


def test_stride_blend_keeps_quaternions_normalized_across_sign_changes(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.directional_commands import blend

    before = np.zeros((5, 31))
    before[:, 3] = 1
    after = before.copy()
    after[:, 3] = -1
    after[:, 7:] = 1
    result = blend(before, after, np.linspace(0, 1, 5)[:, None])
    np.testing.assert_array_equal(result[:, 3:7], before[:, 3:7])
    np.testing.assert_allclose(result[[0, 2, 4], 7], [0, 0.5, 1])
