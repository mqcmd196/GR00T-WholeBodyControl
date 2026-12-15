"""Proprioceptive teacher for the explicit floor-recovery command in simulation."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ContactVelocityInput(nn.Linear):
    """Retain the bilateral projection and add a separate pelvis-frame velocity contribution."""

    def forward(self, x):
        bilateral = F.linear(x[..., :85].contiguous(), self.weight[:, :85].contiguous(), self.bias)
        return bilateral + F.linear(x[..., 85:], self.weight[:, 85:])


class Getup(nn.Module):
    def __init__(self, inputs=80):
        super().__init__()
        if inputs not in (80, 83, 85, 88):
            raise ValueError("Unexpected SDK observation width")
        projection = ContactVelocityInput if inputs == 88 else nn.Linear
        self.actor = nn.Sequential(
            projection(inputs, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 24)
        )
        self.value = nn.Sequential(
            projection(inputs, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)
        )
        self.log_std = nn.Parameter(torch.full((24,), -1.35))

    def distribution(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.clamp(-3.5, 0).exp())


def sdk_action(sdk, delta):
    lo, hi = sdk.limits
    return ((np.clip(sdk.offset + delta, lo, hi) - sdk.offset) / sdk.scale).clip(-20, 20)


def policy_state(state, *, contact_velocity=False):
    if contact_velocity and state.shape[-1] != 95:
        raise ValueError("Bilateral loads and pelvis-frame velocity need the 95-column SDK measurement")
    if state.shape[-1] == 95:
        parts = [state[..., :80], state[..., 90:95].clamp(-2, 2)]
        if contact_velocity:
            parts.append(state[..., 87:90])
        return torch.cat(parts, dim=-1)
    if state.shape[-1] == 90:
        return torch.cat((state[..., :80], state[..., 87:90]), dim=-1)
    return state[..., :80]


def posture_reward(observed, previous, delta, prior_delta, *, braking=False):
    def potential(x):
        h = (x[:, 78] / 0.70).clamp(0, 1)
        up = ((x[:, 74] + 1) * 0.5).clamp(0, 1)
        return 2 * h + up + h * up

    # Keep a dense progress term through prone, crouched and foot-supported configurations.
    # The continuing reward is greatest for feet-only upright support at low horizontal speed.
    stable = (observed[:, 78] > 0.65) & (observed[:, 74] > 0.85) & (observed[:, 85] > 0.5)
    posture = potential(observed)
    reward = (
        (posture - potential(previous)) * 8
        + 0.08 * posture
        + stable.float() * (1.0 + torch.exp(-observed[:, 86].square() * 4))
    )
    if braking:
        # Integrating planar speed bounds horizontal drift over a standing window.
        # 0.10 m/s sustained for two seconds consumes the 0.20 m displacement allowance.
        speed = observed[:, 86]
        reward = reward + stable.float() * (torch.exp(-(speed / 0.10).square()) - 2 * speed.clamp(max=2))
    effort = (delta - prior_delta).square().mean(-1)
    return reward - 0.025 * effort, stable
