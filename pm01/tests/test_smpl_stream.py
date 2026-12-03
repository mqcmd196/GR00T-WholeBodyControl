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


def test_short_forecast_uses_only_received_frames_and_preserves_measured_ankles():
    consumed = []

    def packets():
        for i in range(12):
            consumed.append(i)
            root = Rotation.from_euler("z", 0.1 * i).as_quat(scalar_first=True)
            yield dict(frame=i, local_joints=np.full((24, 3), 0.01 * i), root_wxyz=root)

    stream = buffered_packets(packets(), 3, forecast=True)
    first = next(stream)
    assert consumed == [0, 1, 2, 3]
    assert first["latest_input_frame"] == 3
    np.testing.assert_allclose(first["local_joints"][:4, 7, 0], 0.01 * np.arange(4))
    assert 0.03 < first["local_joints"][-1, 7, 0] < 0.06
    np.testing.assert_allclose(np.linalg.norm(first["root_wxyz"], axis=-1), 1, atol=1e-6)
    last = list(stream)[-1]
    assert last["frame"] == last["latest_input_frame"] == 11
    np.testing.assert_allclose(last["local_joints"], 0.11)


def test_learned_pico_forecast_reads_only_available_history_and_flushes_at_eof(tmp_path):
    from pm01.pico_forecast import HORIZON, LAGS, PoseForecast

    weights = np.zeros((72 * len(LAGS), 72 * HORIZON), dtype=np.float32)
    for i in range(HORIZON):
        weights[:72, 72 * i : 72 * (i + 1)] = np.eye(72) * (i + 1)
    path = tmp_path / "weights.npz"
    np.savez(path, weights=weights, lags=LAGS, fps=50, lookahead=3)
    model = PoseForecast(path)
    consumed = []

    def stream():
        for i in range(15):
            consumed.append(i)
            yield dict(frame=i, local_joints=np.full((24, 3), i * 0.01), root_wxyz=[1, 0, 0, 0])

    count = 0
    for i, row in enumerate(buffered_packets(stream(), 3, pose_forecast=model)):
        latest = min(14, i + 3)
        assert row["latest_input_frame"] == consumed[-1] == latest
        ticks = i + np.arange(10)
        if i + 3 > latest:
            ticks = np.minimum(ticks, latest)
        np.testing.assert_allclose(row["local_joints"][:, 7, 1], 0.01 * ticks, atol=1e-6)
        count += 1
    assert count == 15
    with pytest.raises(ValueError, match="three"):
        list(buffered_packets([], 9, pose_forecast=model))
    with pytest.raises(ValueError, match="local_joints"):
        list(buffered_packets([dict(frame=0, pose_aa=np.zeros(72))], 3, pose_forecast=model))


def test_adaptive_forecast_uses_only_measured_history_and_preserves_stationary_joints(tmp_path):
    from pm01.pico_forecast import HORIZON, LAGS, AdaptivePoseForecast

    bands = np.zeros((72 * len(LAGS), 72 * HORIZON), dtype=np.float32)
    for i in range(HORIZON):
        bands[:72, 72 * i : 72 * (i + 1)] = np.eye(72) * (i + 1)
    path = tmp_path / "constant-speed.npz"
    np.savez(path, weights=bands, lags=LAGS, fps=50, lookahead=3)
    model = AdaptivePoseForecast(path)
    positions = np.zeros((45, 24, 3), dtype=np.float32)
    positions[:, 7, 0] = np.arange(45) * 0.02
    seen = []

    def samples():
        for i, pose in enumerate(positions):
            seen.append(i)
            yield dict(frame=i, local_joints=pose, root_wxyz=[1, 0, 0, 0])

    for i, row in enumerate(buffered_packets(samples(), 3, pose_forecast=model)):
        available = min(i + 3, len(positions) - 1)
        assert row["latest_input_frame"] == seen[-1] == available
        np.testing.assert_array_equal(row["local_joints"][: available - i + 1], positions[i : available + 1])
        np.testing.assert_array_equal(row["local_joints"][:, 8], 0)
        if i == 26:
            # Eight past forecasts now have measured targets: use the accurate constant-speed model.
            assert abs(row["local_joints"][-1, 7, 0] - positions[i + 9, 7, 0]) < 0.005
