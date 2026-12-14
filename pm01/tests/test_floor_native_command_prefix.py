from types import SimpleNamespace

import numpy as np
import torch

from pm01.floor_native_command_prefix import PREFIX_TICKS, NativePrefix


def test_native_prefix_updates_only_during_low_start():
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))

    class Actor:
        actor_module = SimpleNamespace(network=torch.nn.Sequential(layer))

        def __call__(self, obs):
            return self.actor_module.network(obs)

    actor = Actor()
    data = SimpleNamespace(xpos=np.array([[0.0, 0.0, 0.2]]))
    sdk = SimpleNamespace(base=0)
    delta = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.4, -0.2]])
    controller = NativePrefix(actor, 100, delta)
    obs = torch.tensor([[[1.5, 0.3]]])
    torch.testing.assert_close(controller.at(obs, {}, 0, data, sdk), obs + delta[-1])
    torch.testing.assert_close(controller.at(obs, {}, PREFIX_TICKS, data, sdk), actor(obs))
    data.xpos[0, 2] = 0.45
    torch.testing.assert_close(controller.at(obs, {}, 0, data, sdk), actor(obs))
