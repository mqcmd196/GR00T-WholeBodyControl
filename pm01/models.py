"""Build the same named PM01 teacher and robot-reference SONIC in training and simulation."""

from omegaconf import OmegaConf
import torch

from gear_sonic.trl.modules.actor_critic_modules import Actor
from pm01.paths import ASSETS, CONFIG

REFERENCE_TERMS = {
    "encoder_index": (1,),
    "command_multi_future_nonflat": (10, 48),
    "motion_anchor_ori_b_mf_nonflat": (10, 6),
    "command_multi_future_root_transforms_nonflat": (10, 9),
}


def pack_reference_tokenizer(terms):
    """Pack named Isaac terms in the order used by the SDK robot-reference policies."""
    pieces = []
    for name, shape in REFERENCE_TERMS.items():
        value = terms[name]
        if tuple(value.shape[1:]) != shape:
            raise ValueError(f"Unexpected {name} shape {tuple(value.shape[1:])}, expected {shape}")
        pieces.append(value.flatten(1))
    return torch.cat(pieces, dim=-1)


def settings():
    dims = REFERENCE_TERMS
    return OmegaConf.create(
        dict(
            obs=dict(
                group_obs_dims=dict(tokenizer=dims), group_obs_names=dict(tokenizer=list(dims))
            ),
            robot=dict(actions_dim=24, algo_obs_dim_dict=dict(actor_obs=780, tokenizer=631)),
        )
    )


def build(student, env_config=None, *, measured_pelvis=False, twist_heading=False, contact_loads=False):
    cfg = OmegaConf.load(CONFIG / "training.yaml")
    if contact_loads:
        if student:
            raise ValueError("Regional contact inputs require the PM01 direct teacher")
        cfg.algo.config.actor.backbone.contact_loads = True
    if twist_heading:
        if student:
            raise ValueError("Z-twist root previews require a direct teacher")
        cfg.algo.config.actor.backbone.twist_heading = True
    if measured_pelvis:
        if student:
            raise ValueError("Pelvis state is a direct teacher input")
        cfg.algo.config.actor.backbone.measured_pelvis = True
    if student:
        cfg.algo.config.actor.backbone = OmegaConf.load(CONFIG / "student.yaml")
    return Actor(
        settings() if env_config is None else env_config,
        cfg.algo.config,
        cfg.algo.config.actor.backbone,
        input_obs_dict=True,
    )


def project(student, interface):
    from gear_sonic.envs.env_utils.joint_utils import G1_ISAACLab_ORDER
    from pm01.paths import REPO, digest, read

    g1_cfg = read(CONFIG / "g1_drive.json")
    if digest(REPO / "gear_sonic/envs/manager_env/robots/g1.py") != g1_cfg["source_sha256"]:
        raise ValueError("Update the G1 projection constants for this robot revision")
    import numpy as np

    from pm01.transfer_projection import make_maps, pattern_values

    g1 = G1_ISAACLab_ORDER
    maps = make_maps(
        g1,
        list(interface.joint_names),
        pattern_values(g1_cfg["offset"], g1),
        np.asarray(interface.action_offset),
        pattern_values(g1_cfg["action_scale"], g1),
        np.asarray(interface.action_scale),
    )
    source = torch.load(ASSETS / "g1_policy.pt", weights_only=True, map_location="cpu", mmap=True)
    state = student.state_dict()
    enc = "actor_module.encoders.g1.module.0."
    dec = "actor_module.decoders.g1_dyn.module."
    for key in state:
        if key == "std":
            continue
        val = source[key]
        if key == enc + "weight":
            w = (val @ maps["ref"]).reshape(-1, 10, 54)
            val = torch.nn.functional.pad(w, (0, 9)).flatten(1)
        elif key == enc + "bias":
            val = val + source[enc + "weight"] @ maps["ref_bias"]
        elif key == dec + "0.weight":
            val = val @ torch.block_diag(torch.eye(64), maps["prop"])
        elif key == dec + "0.bias":
            val = val + source[dec + "0.weight"] @ torch.cat([torch.zeros(64), maps["prop_bias"]])
        elif key == dec + "12.weight":
            val = maps["action"] @ val
        elif key == dec + "12.bias":
            val = maps["action"] @ val + maps["action_bias"]
        if val.shape != state[key].shape:
            raise ValueError(
                f"Incompatible release weight {key}: {val.shape} vs {state[key].shape}"
            )
        state[key] = val
    student.load_state_dict(state, strict=True)
    student.std.requires_grad_(False)
