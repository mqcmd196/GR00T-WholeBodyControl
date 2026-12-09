from types import SimpleNamespace

import pytest
import torch


def test_measured_pelvis_uses_link_origin_and_local_ground():
    from pm01.direct_teacher_observations import measured_pelvis_vertical

    data = SimpleNamespace(root_link_pos_w=torch.tensor([[0., 0., 2.25]]),
                           root_link_lin_vel_w=torch.tensor([[4., -3., -.7]]))
    class Scene(dict):
        env_origins = torch.tensor([[1., 0., 2.]])
    env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)))
    torch.testing.assert_close(measured_pelvis_vertical(env), torch.tensor([[.25, -.7]]))


def test_widening_preserves_actions_and_optimizer(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.prepare_pelvis_teacher import FIRST, VERSION, widen_checkpoint

    w = torch.randn(5, 1410)
    momentum = torch.randn_like(w)
    payload = dict(policy={FIRST: w}, updates=0,
                   optimizer=dict(state={3: dict(exp_avg=momentum.clone(), exp_avg_sq=momentum.square(), step=753)}))
    widen_checkpoint(payload)
    extended = payload["policy"][FIRST]
    torch.testing.assert_close(extended[:, :-2], w, rtol=0, atol=0)
    assert not extended[:, -2:].count_nonzero() and payload["policy"][VERSION].item() == 1
    moments = payload["optimizer"]["state"][3]
    assert moments["step"] == 753 and not moments["exp_avg_sq"][:, -2:].count_nonzero()
    torch.testing.assert_close(moments["exp_avg"][:, :-2], momentum)
    with pytest.raises(ValueError):
        widen_checkpoint(payload)


def test_counterfactual_labels_keep_the_original_motor_command(monkeypatch, tmp_path):
    import numpy as np
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_pelvis_sensitivity import PelvisComparison

    def policy(obs):
        z, vz = obs["measured_pelvis_vertical"].unbind(-1)
        return (2 * z + 4 * vz).unsqueeze(-1).expand(-1, -1, 24)

    ctrl = PelvisComparison(policy, 20)
    observed = {"measured_pelvis_vertical": torch.tensor([[[.1, -.1]]])}
    ref = {"root_pos_w": np.array([[0., 0., .3]]), "body_lin_vel_w": np.array([[[0., 0., .4]]])}
    target = ctrl.at(observed, ref, 0, None, SimpleNamespace(scale=np.full(24,.5)))
    torch.testing.assert_close(target, policy(observed))
    np.testing.assert_allclose(ctrl.input_error, [.2,.5], atol=1e-6)
    np.testing.assert_allclose(ctrl.target_change[0], .2, atol=1e-6)
    np.testing.assert_allclose(ctrl.target_change[1], 1., atol=1e-6)
