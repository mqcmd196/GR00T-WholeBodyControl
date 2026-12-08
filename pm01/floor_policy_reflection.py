"""Evaluate one SONIC policy in reflected coordinates on left-knee floor starts in MuJoCo."""

import numpy as np
import torch

from pm01.directional_commands import mirror_stride


class PolicyReflection:
    def __init__(self, sdk):
        basis = np.zeros((24, 31))
        basis[:, 3] = 1.0
        basis[:, 7:] = np.eye(24)
        matrix = mirror_stride(basis, sdk)[:, 7:]
        if not (
            np.array_equal(matrix @ matrix, np.eye(24))
            and np.allclose(sdk.offset @ matrix, sdk.offset)
            and np.allclose(sdk.scale @ abs(matrix), sdk.scale)
        ):
            raise ValueError("Reflection must preserve the configured SDK action offsets and scales")
        self.matrix = torch.from_numpy(matrix).float()
        self.polar = torch.tensor([1, -1, 1])
        self.rot6d = torch.tensor([1, -1, -1, 1, 1, -1])

    def observations(self, obs):
        spin, position, velocity, previous, gravity = obs["actor_obs"].split([30, 240, 240, 240, 30], dim=-1)
        kind, future_q, future_v, orientation, trajectory = obs["tokenizer"].split([1, 240, 240, 60, 90], dim=-1)

        def vectors(x, signs):
            return (x.unflatten(-1, (10, len(signs))) * signs).flatten(-2)

        def joints(x):
            return (x.unflatten(-1, (10, 24)) @ self.matrix).flatten(-2)

        prop = [
            vectors(spin, -self.polar),
            joints(position),
            joints(velocity),
            joints(previous),
            vectors(gravity, self.polar),
        ]
        token = [
            kind,
            joints(future_q),
            joints(future_v),
            vectors(orientation, self.rot6d),
            vectors(trajectory, torch.cat((self.polar, self.rot6d))),
        ]
        return {**obs, "actor_obs": torch.cat(prop, -1), "tokenizer": torch.cat(token, -1)}


class KneeStartPolicy:
    def __init__(self, actor, sdk):
        self.actor = actor
        self.transform = PolicyReflection(sdk)
        self.left_knee = sdk.m.body("LINK_KNEE_PITCH_L").id

    def at(self, obs, ref, t, data, sdk):
        if t == 0:
            self.reflected = False
            self.decided = sdk.initial_height >= 0.45
            self.support_tick = None
        if not self.decided and t <= 6:
            loads = sdk.nonfoot_load(data)
            if sum(loads.values()) >= 0.1 * sdk.weight_n:
                self.reflected = max(loads, key=loads.get) == self.left_knee
                self.support_tick = t
                self.decided = True
        if self.reflected:
            return self.actor(self.transform.observations(obs)) @ self.transform.matrix
        return self.actor(obs)
