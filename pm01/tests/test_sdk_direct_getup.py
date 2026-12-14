import numpy as np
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
