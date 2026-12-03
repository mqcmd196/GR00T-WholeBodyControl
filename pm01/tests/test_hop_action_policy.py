import numpy as np
import torch

from pm01.hop_action_policy import PREFIX, ActionCorrection, measured_state


def test_prefix_uses_current_proprioception_then_restores_the_live_actor():
    prop = np.arange(780, dtype=np.float32)
    base = np.linspace(-1, 1, 24, dtype=np.float32)
    x = measured_state(prop, base)
    np.testing.assert_array_equal(x[-24:], base)
    np.testing.assert_array_equal(x[51:99], prop[702:750])
    weights = dict(
        state=np.tile(x, (80, 1)),
        scale=np.ones((8, 126)),
        offset=np.full((80, 24), 0.25),
        gain=np.zeros((8, 126, 24)),
    )

    def actor(obs):
        return torch.tensor(base)

    controller = ActionCorrection(weights, actor)
    obs = dict(actor_obs=torch.tensor(prop))
    np.testing.assert_allclose(controller.at(obs, None, PREFIX - 1, None, None), base + 0.25)
    np.testing.assert_array_equal(controller.at(obs, None, PREFIX, None, None), base)
