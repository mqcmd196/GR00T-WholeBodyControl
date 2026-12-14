"""Proprioceptive teacher for the explicit floor-recovery command in simulation."""

import numpy as np
import torch
from torch import nn


class Getup(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(80, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 24))
        self.value = nn.Sequential(nn.Linear(80, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))
        self.log_std = nn.Parameter(torch.full((24,), -1.35))

    def distribution(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.clamp(-3.5, 0).exp())


def sdk_action(sdk, delta):
    lo, hi = sdk.limits
    return ((np.clip(sdk.offset + delta, lo, hi) - sdk.offset) / sdk.scale).clip(-20, 20)


def posture_reward(observed, previous, delta, prior_delta):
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
    effort = (delta - prior_delta).square().mean(-1)
    return reward - 0.025 * effort, stable
