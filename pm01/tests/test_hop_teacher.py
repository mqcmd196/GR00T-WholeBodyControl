import os

import numpy as np


def test_hop_requires_takeoff_foot_landing_and_standing_at_end(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.hop_teacher import evaluate_jump

    posture = np.tile([0.75, 1.0], (110, 1))
    contacts = [{5} for _ in range(110)]
    clearance = [0.0] * 110
    for i in range(45, 50):
        contacts[i] = set()
        clearance[i] = 0.06
    assert evaluate_jump(clearance, contacts, posture, {5, 6}, expected_frames=110)["success"]
    contacts[50] = {7}
    assert not evaluate_jump(clearance, contacts, posture, {5, 6}, expected_frames=110)["success"]
    contacts[50] = {5}
    for i in range(45):
        contacts[i] = set()
    assert not evaluate_jump(clearance, contacts, posture, {5, 6}, expected_frames=110)["success"]


def test_floor_training_requires_low_pose_followed_by_25_upright_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.prepare_floor_teacher import floor_span

    n = 125
    positions = np.zeros((n, 3))
    positions[:, 2] = 0.32
    positions[70:, 2] = 0.71
    rotations = np.tile([1.0, 0, 0, 0], (n, 1))
    item = dict(fps=50, root_trans_offset=positions, root_rot=rotations)
    assert floor_span(item) == (19, n)
    rotations[70:] = [0, 1, 0, 0]
    assert floor_span(item) is None
    rotations[-24:] = [1, 0, 0, 0]
    assert floor_span(item) is None


def test_batched_tracker_codes_use_live_token_order(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from scipy.spatial.transform import Rotation
    import torch

    from pm01.headset_reference import ReferenceFit
    from pm01.tracker_endpoint_fit import tracking_token

    p = torch.arange(2 * 630, dtype=torch.float32).view(2, 630) / 300
    base = Rotation.from_euler("xyz", [0.25, -0.17, 0.41])
    yaw = -0.23
    frame = (base.inv() * Rotation.from_euler("z", yaw)).as_matrix()
    batched = tracking_token(p, torch.from_numpy(frame).float().expand(2, -1, -1))
    for i, sample in enumerate(p):
        true_token = ReferenceFit.command(
            sample, yaw, base.as_quat(scalar_first=True), None, lambda obs: obs["tokenizer"]
        )
        torch.testing.assert_close(batched[i], true_token.flatten(), atol=1e-6, rtol=1e-6)
