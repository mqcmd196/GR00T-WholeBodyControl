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
        assert [p["latest_input_frame"] for p in emitted] == [min(length - 1, i + 9) for i in range(length)]
        np.testing.assert_allclose(
            [p["tracker_features"] for p in emitted],
            features(np.stack(positions), np.stack(rotations)),
            atol=2e-6,
        )
        np.testing.assert_allclose([p["tracker_yaw"] for p in emitted], head_yaw(np.stack(rotations)[:, 2]))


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

    token = ReferenceFit().command(torch.from_numpy(p), yaw, robot.as_quat(scalar_first=True), prop, echo)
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


@pytest.mark.parametrize("preview", [0, 3, 9])
def test_invalid_ankle_packets_match_dropout_training_and_recover(preview):
    from pm01.headset import HISTORY

    rng = np.random.default_rng(4321)
    n = 100
    xyz = rng.normal(size=(n, 5, 3))
    quat = Rotation.random(n * 5, random_state=rng).as_quat().reshape(n, 5, 4)
    valid = np.ones((n, 2), dtype=bool)
    valid[12:32, 0] = False
    valid[38:58, 1] = False
    packets = []
    for i in range(n):
        positions = TO_ROBOT.inv().apply(xyz[i])
        rotations = (TO_ROBOT.inv() * Rotation.from_quat(quat[i]) * TO_ROBOT).as_quat()
        positions[3:][~valid[i]] = np.nan
        rotations[3:][~valid[i]] = 0
        packets.append(dict(frame=i, openxr_position=positions, openxr_xyzw=rotations, ankle_valid=valid[i]))
    offsets = HISTORY + preview
    emitted = list(buffered_packets(packets, ankles=True, offsets=offsets))
    assert [row["latest_input_frame"] for row in emitted] == list(np.minimum(np.arange(n) + preview, n - 1))
    result = np.stack([row["tracker_features"] for row in emitted])
    np.testing.assert_allclose(result, features(xyz, quat, offsets, valid), atol=3e-5)
    np.testing.assert_allclose(result[-1], features(xyz, quat, offsets)[-1], atol=3e-5)


def test_stationary_ankle_outage_expires_and_resets_without_lookahead():
    from pm01.headset import HISTORY
    from pm01.planted_tracker import PlantedAnkles

    offsets = HISTORY + 3
    n = 56
    world = np.zeros((n, 5, 3))
    world[:, 2, 0] = np.arange(n) * 0.007
    world[:, 3] = [0.15, 0.09, 0.11]
    world[:, 4, 0] = np.arange(n) * 0.014
    quat = np.tile([0, 0, 0, 1.0], (n, 5, 1))
    valid = np.ones((n, 2), dtype=bool)
    valid[12:38] = False
    raw = world.copy()
    raw[12:38, 3:] = np.nan
    hold = PlantedAnkles()
    effective = []
    poses = []
    packets = []
    for t in range(n):
        p, _, availability = hold.update(raw[t], quat[t], valid[t])
        poses.append(p)
        effective.append(availability)
        packets.append(
            dict(
                frame=t,
                openxr_position=TO_ROBOT.inv().apply(raw[t]),
                openxr_xyzw=quat[t],
                ankle_valid=valid[t].tolist(),
            )
        )
    assert hold.filled == [20, 0]
    np.testing.assert_array_equal(np.array(effective)[12:32], np.tile([True, False], (20, 1)))
    np.testing.assert_array_equal(np.array(effective)[32:38], np.zeros((6, 2), dtype=bool))
    stream = list(buffered_packets(packets, ankles=True, offsets=offsets, hold_planted=True))
    np.testing.assert_array_equal([p["latest_input_frame"] for p in stream], np.minimum(np.arange(n) + 3, n - 1))
    np.testing.assert_allclose(
        [p["tracker_features"] for p in stream],
        features(np.array(poses), quat, offsets, np.array(effective)),
        atol=2e-5,
    )


@pytest.mark.parametrize("ankles", [False, True])
def test_reflected_features_match_a_reflected_rigid_body_recording(ankles):
    import torch

    from pm01.headset import HISTORY
    from pm01.tracker_leg_history import PAST
    from pm01.tracker_symmetry import mirror_sensors

    n, sensors = 93, (5 if ankles else 3)
    rng = np.random.default_rng(9791)
    xyz = rng.normal(size=(n, sensors, 3))
    rot = Rotation.random(n * sensors, random_state=rng).as_matrix().reshape(n, sensors, 3, 3)
    m = np.diag([1.0, -1.0, 1.0])
    order = [1, 0, 2] + ([4, 3] if ankles else [])
    def quat(mat):
        return Rotation.from_matrix(mat.reshape(-1, 3, 3)).as_quat().reshape(n, sensors, 4)
    offsets = HISTORY + 3 if ankles else np.r_[PAST, HISTORY + 3]
    current = features(xyz, quat(rot), offsets)
    mirror = features(xyz[:, order] @ m, quat(m @ rot[:, order] @ m), offsets)
    observed = mirror_sensors(torch.from_numpy(current), ankles)
    np.testing.assert_allclose(observed, mirror, atol=1.e-5)
    np.testing.assert_array_equal(mirror_sensors(observed, ankles), current)
    packets = [dict(frame=i, openxr_position=TO_ROBOT.inv().apply(xyz[i]),
                    openxr_xyzw=(TO_ROBOT.inv() * Rotation.from_matrix(rot[i]) * TO_ROBOT).as_quat())
               for i in range(n)]
    live = list(buffered_packets(packets, ankles=ankles, offsets=offsets))
    np.testing.assert_allclose([r["tracker_features"] for r in live], current, atol=2.e-5)
    assert [r["latest_input_frame"] for r in live] == list(np.minimum(np.arange(n) + 3, n - 1))


def test_physical_tracker_policy_gets_only_inferred_target_and_measured_state(monkeypatch, tmp_path):
    import os
    from types import SimpleNamespace

    import torch

    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.sdk_training import Episode
    from pm01.tracker_physical_training import TrackerEpisode, attach_predictions

    obj = object.__new__(TrackerEpisode)
    obj.sdk = SimpleNamespace(base=0)
    obj.data = SimpleNamespace(xquat=np.array([[1, 0, 0, 0]]))
    obj.t = 3
    obj.ref = {"dof_pos": np.zeros((5, 24))}
    pose = np.zeros((4, 630), "f")
    pose.reshape(4, 10, 63)[..., 48:54] = [1, 0, 0, 1, 0, 0]
    pose[:, 0] = np.arange(4)
    attach_predictions({"clip": obj.ref}, {"clip": (pose, np.zeros(4))})
    prop = torch.zeros(1, 1, 780)
    monkeypatch.setattr(Episode, "obs", lambda _: {"actor_obs": prop, "tokenizer": torch.full((1, 1, 631), float("nan"))})
    actual = obj.obs()
    assert actual["actor_obs"] is prop and torch.isfinite(actual["tokenizer"]).all()
    assert actual["tokenizer"][0, 0, 1] == 3
    obj.t = 4
    assert torch.equal(actual["tokenizer"], obj.obs()["tokenizer"])
