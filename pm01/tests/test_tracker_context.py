import torch
from torch import nn


class Backbone(nn.Module):
    def quantizer(self, latent):
        return latent, None

    def forward_with_external_tokens(self, inputs, tokens):
        return tokens.flatten(1)[:, :24]


def test_state_adapter_starts_at_parent_and_round_trips(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.modalities import ModeController

    actor = nn.Module()
    actor.actor_module = Backbone()
    ctl = ModeController(actor, "headset")
    f = torch.randn(3, 310)
    p = torch.randn(3, 1, 780)
    frozen = ctl(f, p).detach()
    ctl.enable_proprioception()
    torch.testing.assert_close(ctl(f, p), frozen, rtol=0, atol=0)
    assert not any(v.requires_grad for v in ctl.encoder.parameters())
    with torch.no_grad():
        ctl.context[-1].weight.fill_(0.001)
    saved = {"context": ctl.context.state_dict(), "encoder": ctl.encoder.state_dict()}
    other = ModeController(actor, "headset")
    other.load_adapter(saved)
    torch.testing.assert_close(ctl(f, p), other(f, p))
    assert not torch.equal(other(f, p), other(f, torch.zeros_like(p)))
