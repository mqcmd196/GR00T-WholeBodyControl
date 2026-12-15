import numpy as np
import pytest
import torch

from pm01.sdk_getup_policy import posture_reward
from pm01.train_sdk_getup import advantages, demo_indices


def test_timeout_bootstraps_last_physical_state_and_separates_following_episode():
    zeros = torch.zeros((2, 1))
    future = torch.tensor([[3.0], [17.0]])
    out = advantages(zeros, zeros, future, torch.tensor([[True], [False]]))
    torch.testing.assert_close(out, 0.99 * future)


def test_upright_reward_requires_loaded_feet_and_height():
    s = torch.zeros((4, 87))
    s[:, 74] = 1
    s[:, 78] = 0.7
    s[:, 85] = 1
    s[1, 85] = 0
    s[2, 78] = 0.64
    s[3, 74] = 0.8
    delta = torch.zeros((4, 24))
    r, stable = posture_reward(s, s, delta, delta)
    assert stable.tolist() == [True, False, False, False] and r[0] > r[1]


def test_demo_draws_equal_recordings_before_frames():
    rng = np.random.default_rng(223)
    indices = demo_indices(rng, np.array([1, 100]), 10000)
    assert abs(np.mean(indices == 0) - 0.5) < 0.02 and indices.min() == 0 and indices.max() == 100


def test_braking_uses_planar_state_and_rewards_stopping_only_on_feet():
    from pm01.sdk_getup_policy import policy_state

    obs = torch.zeros(3, 90)
    obs[:, 74] = 1
    obs[:, 78] = 0.70
    obs[:2, 85] = 1
    obs[1:, 86] = 0.6
    obs[1:, 87] = -0.6
    policy = policy_state(obs)
    assert policy.shape == (3, 83)
    torch.testing.assert_close(policy[:, -3:], obs[:, 87:])
    d = torch.zeros(3, 24)
    basic, stable = posture_reward(obs, obs, d, d)
    braking, active = posture_reward(obs, obs, d, d, braking=True)
    assert torch.equal(active, stable)
    assert braking[0] > basic[0] and braking[1] < basic[1] and braking[2] == basic[2]


@pytest.mark.parametrize(("base_width", "width"), [(80, 83), (80, 85), (85, 88)])
def test_resume_keeps_actor_critic_and_adam_when_extending_observations(tmp_path, base_width, width):
    from pm01.sdk_getup_policy import Getup
    from pm01.train_sdk_getup import restore, save

    parent = Getup(base_width)
    opt = torch.optim.Adam(parent.parameters(), lr=0.0002)
    x = torch.randn(5, base_width)
    (parent.actor(x).sum() + parent.value(x).sum() + parent.log_std.sum()).backward()
    opt.step()
    path = tmp_path / "parent.pt"
    save(path, parent, opt, 1, {"dataset": "demo"}, 0.0, base_updates=1599)
    net = Getup(width)
    child_opt = torch.optim.Adam(net.parameters(), lr=0.0002)
    assert restore(path, net, child_opt, "demo") == 1600
    y = torch.cat((x, torch.randn(5, width - base_width)), dim=1)
    for src, dst in ((parent.actor, net.actor), (parent.value, net.value)):
        torch.testing.assert_close(dst(y), src(x))
        assert dst[0].weight[:, base_width:].count_nonzero() == 0
        for key in ("exp_avg", "exp_avg_sq"):
            moments = child_opt.state[dst[0].weight][key]
            torch.testing.assert_close(moments[:, :base_width], opt.state[src[0].weight][key])
            assert moments[:, base_width:].count_nonzero() == 0


def test_extra_floor_draws_balance_region_then_person():
    from pm01.sdk_getup_starts import source_weights

    rows = [
        dict(region=reg, subject=p)
        for reg, p in [("shoulder", "a"), ("shoulder", "a"), ("shoulder", "b"), ("chest", "c")]
    ]
    np.testing.assert_allclose(source_weights(rows), [0.125, 0.125, 0.25, 0.5])


def test_extra_floor_frames_count_real_resets_and_initial_contact(tmp_path):
    from types import SimpleNamespace

    from pm01.paths import digest, write
    from pm01.sdk_getup_starts import FloorStarts

    src = tmp_path / "bank.npz"
    np.savez(src, qpos=np.ones((1, 2)), names=["joint"], weights=[1.0])
    write(
        tmp_path / "bank.json",
        dict(
            train_only=True,
            independent_test_used=False,
            dataset="train",
            bank=digest(src),
            rows=[dict(key="s", region="shoulder", subject="a")],
        ),
    )
    bank = FloorStarts(tmp_path, "train", SimpleNamespace(names=["joint"], m=SimpleNamespace(nq=2)), 3)
    bank.ids[:] = [0, 0, -1]
    raw = np.zeros((3, 87))
    raw[0, 81] = 0.2
    raw[1, 83] = 0.4
    bank.observe(raw, np.array([0, 6, 1]))
    assert bank.metrics()["s"] == dict(draws=0, frames=2, first_six=1, arm_or_trunk_loaded=1)
    bank.choose(0, "knee", np.zeros(2))
    assert bank.ids[0] == -1


def test_measured_contact_inputs_are_signed_and_exclude_scores_and_speed():
    from pm01.sdk_getup_policy import policy_state

    x = torch.zeros(3, 95)
    x[:, 80:90] = 13
    x[:, 90:] = torch.tensor([-3.0, -0.25, 0.0, 1.5, 4.0])
    y = policy_state(x)
    assert y.shape == (3, 85)
    torch.testing.assert_close(y[:, :80], x[:, :80])
    torch.testing.assert_close(y[:, 80:], x[:, 90:].clamp(-2, 2))


def test_training_collision_choice_changes_only_the_native_ccd_bit():
    import mujoco

    from pm01.train_sdk_getup import configure_training_collision

    model = mujoco.MjModel.from_xml_string("<mujoco><option><flag gravity='disable'/></option></mujoco>")
    original = int(model.opt.disableflags)
    configure_training_collision(model, "sdk")
    assert model.opt.disableflags == original
    configure_training_collision(model, "libccd")
    assert model.opt.disableflags == (original | int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD))


def test_checkpoint_grid_can_continue_an_interrupted_series():
    from pm01.train_sdk_getup import checkpoint_schedule

    assert checkpoint_schedule(802, None) == [0, 400, 800, 802]
    local = list(range(170, 2571, 400))
    assert [i + 630 for i in checkpoint_schedule(2570, local)] == [630, *range(800, 3201, 400)]
    with pytest.raises(ValueError):
        checkpoint_schedule(10, [11])


def test_velocity_follows_contact_columns_without_changing_score_or_reward_inputs():
    from pm01.sdk_getup_policy import policy_state

    state = torch.arange(95, dtype=torch.float32).expand(2, -1)
    obs = policy_state(state, contact_velocity=True)
    assert obs.shape == (2, 88)
    torch.testing.assert_close(obs[:, :85], policy_state(state))
    torch.testing.assert_close(obs[:, 85:], state[:, 87:90])
    with pytest.raises(ValueError):
        policy_state(state[:, :90], contact_velocity=True)
