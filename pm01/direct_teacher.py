"""Standalone PM01 reference-conditioned controller; no SONIC weights or tokens."""

import math
import torch
from torch import nn

from pm01.direct_teacher_observations import twist_heading_preview


def mlp(dim, widths, output):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(dim, width), nn.LayerNorm(width), nn.SiLU()])
        dim = width
    layers.append(nn.Linear(dim, output))
    nn.init.normal_(layers[-1].weight, std=0.001)
    nn.init.zeros_(layers[-1].bias)
    return nn.Sequential(*layers)


class DirectTeacher(nn.Module):
    def __init__(
        self,
        env_config,
        joint_names,
        action_offset,
        action_scale,
        obs_dim_dict=None,
        algo_config=None,
        module_dim_dict=None,
        widths=(1024, 512, 256),
        measured_pelvis=False,
        twist_heading=False,
        contact_loads=False,
    ):
        super().__init__()
        self.pm_joint_names = list(joint_names)
        assert len(self.pm_joint_names) == 24 and env_config.robot.actions_dim == 24
        dims = env_config.obs.group_obs_dims["tokenizer"]
        self.specs = {}
        offset = 0
        for name in env_config.obs.group_obs_names["tokenizer"]:
            shape = tuple(dims[name])
            size = math.prod(shape)
            self.specs[name] = (offset, offset + size, shape)
            offset += size
        self.tokenizer_dim = offset
        assert self.specs["command_multi_future_nonflat"][2] == (10, 48)
        assert self.specs["motion_anchor_ori_b_mf_nonflat"][2] == (10, 6)
        assert self.specs["command_multi_future_root_transforms_nonflat"][2] == (10, 9)
        self.register_buffer("action_offset", torch.tensor(action_offset, dtype=torch.float32))
        self.register_buffer("action_scale", torch.tensor(action_scale, dtype=torch.float32))
        assert self.action_offset.shape == self.action_scale.shape == (24,)
        assert (self.action_scale > 0).all()
        self.twist_heading = twist_heading
        if twist_heading:
            self.register_buffer("twist_heading_version", torch.tensor(1))
        self.measured_pelvis = measured_pelvis
        if measured_pelvis:
            self.register_buffer("pelvis_state_version", torch.tensor(1))
        self.contact_loads = contact_loads
        if contact_loads:
            self.register_buffer("contact_load_version", torch.tensor(1))
        self.network = mlp((5 if contact_loads else 0) + 780 + 480 + 60 + 90 + (2 if measured_pelvis else 0), widths, 24)
        self.transfer_report = dict(
            method="standalone_PM01_direct_reference_teacher",
            source_checkpoint=None,
            frozen_parameters=0,
            trainable_parameters=sum(p.numel() for p in self.parameters()),
            reference="10frames of PM01 q/dq, robot-relative reference orientation, heading-local root trajectory",
            action="(current_reference_q-default_q)/action_scale + fully_trainable_network",
            prior_policy=False,
            latent_quantization=False,
            action_replay=False,
            input_modes=["robot_reference"],
            smpl_trained=False,
            teleop_trained=False,
        )

    def parse(self, obs):
        flat = obs["tokenizer"]
        assert flat.shape[-1] == self.tokenizer_dim
        return {
            name: flat[..., start:end].reshape(flat.shape[:-1] + shape)
            for name, (start, end, shape) in self.specs.items()
        }

    def features(self, obs):
        ref = self.parse(obs)
        shape = obs["actor_obs"].shape[:-1]
        assert obs["actor_obs"].shape[-1] == 780
        # The simulator concatenates ALL q frames followed by ALL dq frames,
        # then reshapes to (10,48). It does NOT interleave q/dq per frame.
        command = ref["command_multi_future_nonflat"].reshape(shape + (480,))
        q, dq = command[..., :240], command[..., 240:]
        prop = obs["actor_obs"]
        # Native policy order is angular velocity, q, dq, actions, gravity;
        # each term has10history frames. Static scaling avoids mutable RMS.
        scaled_prop = torch.cat(
            [
                prop[..., :30] * 0.25,
                prop[..., 30:270],
                prop[..., 270:510] * 0.05,
                prop[..., 510:750] * 0.25,
                prop[..., 750:],
            ],
            -1,
        )
        preview = ref["command_multi_future_root_transforms_nonflat"]
        if self.twist_heading:
            preview = twist_heading_preview(preview)
        x = torch.cat(
            [
                scaled_prop,
                q,
                dq * 0.05,
                ref["motion_anchor_ori_b_mf_nonflat"].reshape(shape + (60,)),
                preview.reshape(shape + (90,)),
            ],
            -1,
        )
        if self.contact_loads:
            loads = ref.get("measured_contact_loads")
            if loads is None:
                loads = obs["measured_contact_loads"]
            if loads.shape != (*shape, 5):
                raise ValueError("Expected five regional PM01 contact loads")
            x = torch.cat([x, loads], dim=-1)
        if self.measured_pelvis:
            # Isaac packs the named term into its tokenizer. The SDK supplies it
            # separately so existing SONIC encoders keep their own input layout.
            state = ref.get("measured_pelvis_vertical")
            if state is None:
                state = obs["measured_pelvis_vertical"]
            if state.shape != (*shape, 2):
                raise ValueError("Expected measured pelvis height and vertical velocity")
            x = torch.cat([x, state], dim=-1)
        return x, q[..., :24]

    def forward(self, obs, **kwargs):
        x, q0 = self.features(obs)
        return (q0 - self.action_offset) / self.action_scale + self.network(x)


class DirectValue(nn.Module):
    def __init__(
        self,
        env_config,
        obs_dim_dict=None,
        algo_config=None,
        module_dim_dict=None,
        widths=(1024, 512, 256),
    ):
        super().__init__()
        dims = obs_dim_dict if obs_dim_dict is not None else env_config.robot.algo_obs_dim_dict
        self.network = mlp(int(dims["critic_obs"]), widths, 1)

    def forward(self, obs, **kwargs):
        return self.network(obs["critic_obs"])
