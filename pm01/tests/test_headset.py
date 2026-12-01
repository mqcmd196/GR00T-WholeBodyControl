"""The streaming encoder must receive exactly the features fitted from recordings."""

import numpy as np
from scipy.spatial.transform import Rotation

from pm01.headset import HeadsetStream, RestingHands, TO_ROBOT, recording
from pm01.vr_input import sample_virtual


def test_offline_and_live_tracking_features_match_during_translation_and_turns():
    positions, quaternions, features = [], [], []
    stream = HeadsetStream()
    for i in range(60):
        t = i / 50
        pos, quat = sample_virtual(t, 0.65)
        heading = Rotation.from_euler("y", 0.2 * t)
        pos = heading.apply(pos)
        quat = (heading * Rotation.from_quat(quat)).as_quat()
        features.append(stream.packet(pos, quat))
        positions.append(TO_ROBOT.apply(pos))
        quaternions.append(
            (TO_ROBOT * Rotation.from_quat(quat) * TO_ROBOT.inv()).as_quat(scalar_first=True)
        )
    base = np.zeros((len(features), 36))
    base[:, 3] = 1
    offline = recording(base, {"position": np.stack(positions), "rotation": np.stack(quaternions)})
    np.testing.assert_allclose(offline, features, atol=2e-6, rtol=1e-5)


def test_resting_hand_reference_cancels_rigid_motion_but_preserves_gestures():
    stream, neutral = HeadsetStream(), RestingHands()
    pos, quat = sample_virtual(0)
    for i in range(35):
        turn = Rotation.from_euler("y", 0.01 * i)
        p = turn.apply(pos) + [0, 0, -0.01 * i]
        q = (turn * Rotation.from_quat(quat)).as_quat()
        np.testing.assert_allclose(stream.packet(p, q), neutral.packet(p, q), atol=2e-6)
    p[0, 1] += 0.12
    assert np.max(np.abs(stream.packet(p, q) - neutral.packet(p, q))) > 0.1


def test_leg_fit_returns_separate_angle_and_velocity_horizons(tmp_path):
    from pm01.tracker_leg_fit import TrackerLegFit

    path = tmp_path / "legs.npz"
    weights = np.zeros((310, 240))
    weights[0, 119] = 1.0
    weights[1, 120] = 2.0
    np.savez(path, center=np.ones(310), scale=np.full(310, 2.0), weights=weights,
             offset=np.zeros(240), low=np.full(240, -1.5), high=np.full(240, 1.5))
    history = np.ones(310)
    history[:2] = (3.0, -3.0)
    q, dq = TrackerLegFit(path).predict(history)
    assert q.shape == dq.shape == (10, 12)
    assert q[-1, -1] == 1.0 and dq[0, 0] == -1.5
    assert np.count_nonzero(q) == np.count_nonzero(dq) == 1
