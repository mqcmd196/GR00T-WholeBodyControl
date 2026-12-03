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


def test_running_ramp_reaches_the_current_target_with_zero_queue(monkeypatch):
    from collections import deque
    from types import SimpleNamespace

    from pm01 import plant

    ids = np.arange(24)
    mdl = SimpleNamespace(actuator_ctrlrange=np.tile([-2.0, 2.0], (24, 1)))
    sdk = SimpleNamespace(m=mdl, act=ids, q=ids, dq=ids, kp=np.ones(24), kd=np.zeros(24),
                          offset=np.zeros(24), scale=np.ones(24))
    data = SimpleNamespace(qvel=np.zeros(24), qpos=np.zeros(24), ctrl=np.zeros(24))
    observed = []
    monkeypatch.setattr(plant.mujoco, "mj_step", lambda m, d: observed.append(d.ctrl.copy()))
    monkeypatch.setattr(plant.mujoco, "mj_forward", lambda m, d: None)
    queue = deque()
    plant.advance(sdk, data, np.ones(24), queue, interpolate_from=np.zeros(24))
    assert not queue
    np.testing.assert_allclose(np.array(observed), np.arange(1, 11)[:, None] * np.ones((1, 24)) / 10)
    observed.clear()
    plant.advance(sdk, data, np.ones(24), queue)
    np.testing.assert_array_equal(observed, np.ones((10, 24)))


def test_running_course_change_keeps_stride_phase_even_during_an_earlier_turn(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation

    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.walk_run_reference import WalkRunReference

    planner = object.__new__(WalkRunReference)
    bank = np.zeros((20, 31))
    bank[:, 0] = np.arange(20) * 0.044
    bank[:, 2] = 0.8
    bank[:, 3] = 1
    bank[:, 7] = np.sin(np.arange(20) * np.pi / 10)
    planner.poses, planner.displacements = {"run": bank}, {"run": np.array([0.88, 0.0])}
    planner.name, planner.facing, planner.phase, planner.switched = "run", 0.0, 0, 0
    planner.origin, planner.bridge = np.zeros(2), None
    planner.geometry = SimpleNamespace(project=lambda poses: True)
    planner.steer_while_running, planner.running_turns = True, 0
    for tick, heading in [(92, 18.0), (123, -12.0)]:
        before = planner.sample(np.array([tick]))
        assert planner.command(tick, "run", heading)
        np.testing.assert_allclose(planner.sample(np.array([tick])), before, atol=1e-10)
    poses = planner.sample(np.arange(123, 310))
    np.testing.assert_allclose(poses[:, 7], bank[np.arange(123, 310) % 20, 7])
    np.testing.assert_allclose(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1), 0.044)
    final_heading = Rotation.from_quat(poses[-1, 3:7], scalar_first=True).as_euler("xyz", degrees=True)[2]
    np.testing.assert_allclose(final_heading, -12.0)
    assert planner.running_turns == 2
