"""Track the two distal arm link heights from SONIC robot-reference observations."""

import math

import numpy as np
import torch
from torch import nn


def extract(sdk):
    """Extract joint screw axes and distal link origins in the neutral base frame."""
    import mujoco

    model = sdk.m
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = sdk.base
    orientation = data.xmat[base].reshape(3, 3)
    origin = data.xpos[base]
    names = list(sdk.names)
    index, axes, anchors, tips, rest = [], [], [], [], []
    for end in sdk.ee:
        body = end
        chain = []
        while body != base:
            if body == 0:
                raise ValueError("End effector is outside the PM01 base subtree")
            first = model.body_jntadr[body]
            count = model.body_jntnum[body]
            if count:
                chain[:0] = range(first, first + count)
            body = model.body_parentid[body]
        if len(chain) != 6 or any(model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in chain):
            raise ValueError("Expected six hinge joints per PM01 ankle or distal arm chain")
        index.append([names.index(model.joint(j).name) for j in chain])
        axes.append(data.xaxis[chain] @ orientation)
        anchors.append((data.xanchor[chain] - origin) @ orientation)
        tips.append((data.xpos[end] - origin) @ orientation)
        rest.append(model.qpos0[model.jnt_qposadr[chain]])

    parameters = dict(
        index=index, axes=axes, anchors=anchors, tips=tips, rest=rest, offset=sdk.offset, scale=sdk.scale
    )
    return {
        key: torch.as_tensor(np.asarray(value), dtype=torch.long if key == "index" else torch.float32)
        for key, value in parameters.items()
    }


class ArmHeight(nn.Module):
    def __init__(self, parameters, gain):
        super().__init__()
        shapes = dict(
            index=(4, 6), axes=(4, 6, 3), anchors=(4, 6, 3), tips=(4, 3), rest=(4, 6), offset=(24,), scale=(24,)
        )
        for key, shape in shapes.items():
            value = parameters[key]
            if value.shape != shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid arm tracking geometry for {key}")
            self.register_buffer(key, value)
        if self.index.dtype != torch.long or self.index.min() < 0 or self.index.max() >= 24:
            raise ValueError("Invalid PM01 joint indices")
        if self.index[2, 0] != self.index[3, 0] or self.index[2:, 1:].unique().numel() != 10:
            raise ValueError("Expected two five-joint arms with a shared waist")
        if not (self.scale > 0).all() or not math.isfinite(gain) or gain < 0:
            raise ValueError("Invalid PM01 action scaling or arm gain")
        self.gain = float(gain)
        self.register_buffer("eye", torch.eye(3, dtype=self.axes.dtype))
        x, y, z = self.axes.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).unflatten(-1, (3, 3))
        self.register_buffer("skew", skew)
        self.register_buffer("skew_squared", skew @ skew)
        # Omit the shared waist to give the correction authority over the arms alone.
        selection = torch.nn.functional.one_hot(self.index[2:, 1:], 24).to(self.axes)
        self.register_buffer("select", selection.reshape(10, 24))

    def kinematics(self, q):
        """Positions and translational joint Jacobians of both ankles and distal arm links."""
        angles = (q[..., self.index] - self.rest)[..., None, None]
        turn = self.eye + angles.sin() * self.skew + (1 - angles.cos()) * self.skew_squared
        shift = (self.anchors - (turn @ self.anchors.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)
        rotation = self.eye
        translation = torch.zeros_like(shift[..., 0, :, :])
        axes, points = [], []
        for j in range(6):
            axes.append((rotation @ self.axes[:, j, :, None]).squeeze(-1))
            points.append((rotation @ self.anchors[:, j, :, None] + translation).squeeze(-1))
            translation = rotation @ shift[..., j, :, :] + translation
            rotation = rotation @ turn[..., j, :, :]
        tip = (rotation @ self.tips.unsqueeze(-1) + translation).squeeze(-1)
        axes = torch.stack(torch.broadcast_tensors(*axes), -2)
        jacobian = torch.linalg.cross(axes, tip.unsqueeze(-2) - torch.stack(points, -2), dim=-1)
        return tip, jacobian

    def forward(self, obs):
        token, history = obs["tokenizer"], obs["actor_obs"]
        measured = history[..., 246:270] + self.offset
        target = token[..., 1:25]
        positions, jacobians = self.kinematics(torch.stack([measured, target], dim=-2))
        actual, desired = positions.unbind(-3)
        up = -history[..., -3:]
        # The tokenizer contains the first two columns of the relative root rotation.
        x, y = token[..., 481:487].unflatten(-1, (3, 2)).unbind(-1)
        inverse = torch.stack([x, y, torch.linalg.cross(x, y, dim=-1)], -2)
        target_up = (inverse @ up.unsqueeze(-1)).squeeze(-1)
        actual_z = (actual * up.unsqueeze(-2)).sum(-1)
        target_z = (desired * target_up.unsqueeze(-2)).sum(-1)
        foot = target_z[..., :2].argmin(dim=-1, keepdim=True)
        support = (actual_z[..., :2] - target_z[..., :2]).gather(-1, foot).clamp(-0.12, 0.12)
        error = support + target_z[..., 2:] - actual_z[..., 2:]
        error = (error.abs() - 0.045).clamp_min(0) * error.sign()
        measured_jacobian = jacobians.select(-4, 0)
        gradient = (measured_jacobian[..., 2:, 1:, :] * up[..., None, None, :]).sum(-1)
        correction = (
            self.gain * error.unsqueeze(-1) * gradient / (gradient.square().sum(-1, keepdim=True) + 0.04**2)
        )
        return (correction.clamp(-0.35, 0.35).flatten(-2) @ self.select) / self.scale


class ArmPolicy(nn.Module):
    def __init__(self, actor, arm):
        super().__init__()
        self.actor = actor
        self.arm = arm

    @property
    def max_rollout_history(self):
        return self.actor.max_rollout_history

    @property
    def actor_module(self):
        return self.actor.actor_module

    def forward(self, obs, **kwargs):
        return self.actor(obs, **kwargs) + self.arm(obs)
