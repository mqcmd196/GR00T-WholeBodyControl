import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pm01.smpl_stream import buffered_packets, preview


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


@pytest.mark.parametrize("length", [0, 3, 10, 17])
@pytest.mark.parametrize("lookahead", [0, 3, 9])
def test_buffer_waits_for_measurements_and_flushes_per_frame_wrists(length, lookahead):
    received = []

    def stream():
        for i in range(length):
            received.append(i)
            yield dict(frame=i, pose_aa=np.full((24, 3), i), wrist=np.full(6, -i))

    count = 0
    for i, packet in enumerate(buffered_packets(stream(), lookahead)):
        indices = np.minimum(i + np.arange(10), min(length - 1, i + lookahead))
        assert packet["frame"] == i and packet["latest_input_frame"] == received[-1] == indices[-1]
        np.testing.assert_array_equal(packet["pose_aa"], np.tile(indices[:, None], (1, 72)))
        np.testing.assert_array_equal(packet["wrist"], np.tile(-indices[:, None], (1, 6)))
        count += 1
    assert count == length


def test_buffer_rejects_sequence_gaps_before_emitting_first_pose():
    with pytest.raises(ValueError, match="out-of-order"):
        next(buffered_packets(dict(frame=i, pose_aa=np.zeros(72)) for i in (0, 2)))
