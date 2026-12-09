from types import SimpleNamespace

import numpy as np
import torch


def test_lift_credit_requires_upward_motion_and_limits_overshoot(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_com_lift import lift_credit

    speed = torch.tensor([-.1, 0., .1, .2, .4, 1.])
    actual = lift_credit(speed, torch.full_like(speed, .2))
    torch.testing.assert_close(actual[:4], torch.tensor([0., 0., .5, 1.]))
    assert 0 <= actual[5] < actual[4] < actual[3]


def test_lift_uses_relative_motion_frame_and_link_com_mass(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    import pm01.floor_com_lift as lift

    monkeypatch.setattr(lift, "WORK", tmp_path)
    (tmp_path / "exercise-panel.json").write_text('{"motions":[{"key":"rise"}]}')
    np.savez(tmp_path / "floor-com.npz", keys=["rise"], lengths=[3], low=[[True, True, False]],
             com_vz=np.array([[0., .2, .2]], dtype="f"))
    v = torch.zeros((5, 2, 6))
    v[:, 0, 2] = .4
    view = SimpleNamespace(get_masses=lambda: torch.tensor([[1., 3.]]).repeat(5, 1),
                           get_link_velocities=lambda: v)
    cmd = SimpleNamespace(motion_ids=torch.tensor([0, 1, 0, 0, 0], dtype=torch.int32),
                          motion_lib=SimpleNamespace(curr_motion_keys=["rise", "ordinary"]),
                          motion_start_time_steps=torch.tensor([1, 1, 0, 1, 2]), time_steps=torch.tensor([0, 0, 0, 1, 3]),
                          robot=SimpleNamespace(root_physx_view=view, data=SimpleNamespace(body_com_lin_vel_w=v[..., :3])))
    tracker = lift.FloorLift(cmd)
    torch.testing.assert_close(tracker.measure(cmd), torch.tensor([.5, 0., 0., 0., 0.]))
    assert tracker.counts.tolist() == [1, 0, 1, 0] and tracker.readback == 0.
    assert tracker.exercise_counts.tolist() == [1, 1]
