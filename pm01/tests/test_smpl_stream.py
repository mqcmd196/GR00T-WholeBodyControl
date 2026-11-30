import numpy as np
from scipy.spatial.transform import Rotation

from pm01.smpl_stream import preview


def test_static_and_first_frame_match_across_axis_angle_wrap():
    current = np.zeros((2, 72))
    current[0, 1] = np.pi + 0.01
    old = current.copy()
    old[0, 1] -= 2 * np.pi
    predicted = preview(current, old, "predict").reshape(-1, 3)
    expected = preview(current, old, "hold").reshape(-1, 3)
    diff = Rotation.from_rotvec(predicted).inv() * Rotation.from_rotvec(expected)
    np.testing.assert_allclose(diff.magnitude(), 0, atol=1.0e-6)


def test_angular_prediction_uses_only_the_given_pair_and_is_bounded():
    current = np.zeros((1, 72))
    current[0, 4] = 0.5
    result = preview(current, np.zeros_like(current), "predict")[0, :, 4]
    assert np.isclose(result[0], 0.5)
    assert np.all(np.diff(result) > 0)
    assert result[-1] < 0.5 + 4 * 0.2
