from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pm01 import getup


def test_bundle_loads_actor_only_and_rejects_nonfinite_parameters(tmp_path):
    states = [getup.Getup(n).actor.state_dict() for n in (85, 80, 80, 88)]
    path = tmp_path / "getup.pt"
    payload = dict(format=getup.FORMAT, teachers=list("abcd"), actors=states)
    torch.save(payload, path)
    actors = getup.load(path)
    for actor, state in zip(actors, states, strict=True):
        assert not actor.actor.training and not hasattr(actor, "value")
        assert not any(p.requires_grad for p in actor.actor.parameters())
        torch.testing.assert_close(actor.actor.state_dict(), state)
    states[3]["0.weight"][0, 0] = torch.nan
    torch.save(payload, path)
    with pytest.raises(ValueError, match="Non-finite"):
        getup.load(path)
    torch.save(dict(payload, teachers=list("abca")), path)
    with pytest.raises(ValueError, match="distinct"):
        getup.load(path)


def test_explicit_command_uses_current_state_once_and_rejects_invalid_timing(monkeypatch):
    sdk = SimpleNamespace(base=0, scale=np.ones(24), offset=np.zeros(24),
                          limits=(-np.ones(24), np.ones(24)))
    data = SimpleNamespace(qpos=np.zeros(31), qvel=np.zeros(30), time=1.0, xpos=np.array([[0., 0., 0.25]]))
    actors = [SimpleNamespace(actor=torch.nn.Sequential(torch.nn.Linear(80, 24))) for _ in range(4)]
    calls = []

    def choose(sdk, data, nets, mode):
        calls.append(mode)
        return dict(chosen=2, ranks=[[0, 1], [0, 2], [100, 110], [0, 0]], forecasts=4,
                    state=getup.state_id(data))

    monkeypatch.setattr(getup, "decide", choose)
    monkeypatch.setattr(getup, "getup_observation", lambda sdk, data, previous, width: np.zeros(width, "f"))
    data.qvel[10] = 1e-3
    with pytest.raises(ValueError, match="stationary"):
        getup.GetupCommand(sdk, data, actors)
    data.qvel[:] = 0
    data.xpos[0, 2] = .5
    with pytest.raises(ValueError, match="low start"):
        getup.GetupCommand(sdk, data, actors)
    data.xpos[0, 2] = .25
    command = getup.GetupCommand(sdk, data, actors)
    first = command.step()
    expected = actors[2].actor[0].bias.detach().numpy()
    np.testing.assert_array_equal(first, expected)
    first[:] = np.nan
    assert np.isfinite(command.previous).all()
    with pytest.raises(ValueError, match="tick"):
        command.step()
    data.time = 1.02
    np.testing.assert_array_equal(command.step(), expected)
    data.time = 1.06
    with pytest.raises(ValueError, match="tick"):
        command.step()
    assert calls == ["nominal"]
