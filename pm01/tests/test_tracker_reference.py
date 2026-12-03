import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pm01.headset import TO_ROBOT
from pm01.headset_reference import buffered_packets, features, head_yaw
from pm01.vr_input import sample_virtual


@pytest.mark.parametrize("length", [0, 1, 7, 9, 10, 51])
def test_stream_matches_training_at_start_and_eof(length):
    packets = []
    positions = []
    rotations = []
    for i in range(length):
        xyz, quat = sample_virtual(i / 50, 0.65)
        turn = Rotation.from_euler("y", i * 0.015)
        xyz, quat = turn.apply(xyz), (turn * Rotation.from_quat(quat)).as_quat()
        packets.append(dict(frame=i, openxr_position=xyz, openxr_xyzw=quat))
        positions.append(TO_ROBOT.apply(xyz))
        rotations.append((TO_ROBOT * Rotation.from_quat(quat) * TO_ROBOT.inv()).as_quat())
    emitted = list(buffered_packets(packets))
    assert len(emitted) == length
    if length:
        assert [p["latest_input_frame"] for p in emitted] == [
            min(length - 1, i + 9) for i in range(length)
        ]
        np.testing.assert_allclose(
            [p["tracker_features"] for p in emitted],
            features(np.stack(positions), np.stack(rotations)),
            atol=2e-6,
        )
        np.testing.assert_allclose(
            [p["tracker_yaw"] for p in emitted], head_yaw(np.stack(rotations)[:, 2])
        )


def test_reference_command_preserves_robot_token_layout_and_world_heading():
    import torch
    from pm01.headset_reference import ReferenceFit

    rng = np.random.default_rng(3)
    p = rng.normal(size=(10, 63)).astype("f")
    yaw = 0.6
    robot = Rotation.from_euler("xyz", [-0.03, 0.07, -0.2])
    source = Rotation.random(10, random_state=rng)
    relative = Rotation.from_euler("z", -yaw) * source
    p[:, 48:54] = relative.as_matrix()[:, :, :2].reshape(10, 6)
    prop = torch.zeros(1, 1, 780)

    def echo(obs):
        assert obs["actor_obs"] is prop
        return obs["tokenizer"]

    token = ReferenceFit().command(
        torch.from_numpy(p), yaw, robot.as_quat(scalar_first=True), prop, echo
    )
    expected = np.r_[
        1.0,
        p[:, :24].ravel(),
        p[:, 24:48].ravel(),
        (robot.inv() * source).as_matrix()[:, :, :2].ravel(),
        p[:, 54:].ravel(),
    ]
    np.testing.assert_allclose(token.flatten(), expected, atol=2e-6)


@pytest.mark.parametrize("ankles", [False, True])
def test_extended_sensor_stream_matches_offline_and_rejects_wrong_sensor_count(ankles):
    from pm01.headset_reference import LONG_OFFSETS, OFFSETS

    rng = np.random.default_rng(816)
    n = 115
    count = 5 if ankles else 3
    xyz = rng.normal(size=(n, count, 3))
    quat = Rotation.random(n * count, random_state=rng).as_quat().reshape(n, count, 4)
    packets = [dict(frame=i, openxr_position=xyz[i], openxr_xyzw=quat[i]) for i in range(n)]
    offsets = OFFSETS if ankles else LONG_OFFSETS
    a = list(buffered_packets(packets, ankles=ankles, offsets=offsets))
    world = TO_ROBOT.apply(xyz.reshape(-1, 3)).reshape(xyz.shape)
    rotations = (TO_ROBOT * Rotation.from_quat(quat.reshape(-1, 4)) * TO_ROBOT.inv()).as_quat().reshape(quat.shape)
    expected = features(world, rotations, offsets)
    np.testing.assert_allclose([r["tracker_features"] for r in a], expected, atol=2e-6)
    assert a[100]["latest_input_frame"] == 109
    with pytest.raises(ValueError, match="tracker count"):
        list(buffered_packets(packets, ankles=not ankles))
