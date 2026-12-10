"""Regional vertical normal-contact forces, in units of simulated robot weight."""

import numpy as np
import torch

# Signs are retained. Contacts between two regions can push them in opposite directions.
GROUPS = ("left_arm", "right_arm", "left_leg", "right_leg", "trunk")


def region(body):
    if body in ("LINK_BASE", "LINK_TORSO_YAW", "LINK_HEAD_YAW", "camera_link_head", "camera_link_torso"):
        return 4
    for pair, names in enumerate((("SHOULDER", "ELBOW"), ("HIP", "KNEE", "ANKLE", "FOOT"))):
        if body.startswith(tuple("LINK_" + n + "_" for n in names)) and body[-2:] in ("_L", "_R"):
            return 2 * pair + int(body.endswith("_R"))
    raise ValueError(f"Unmapped PM01 contact body {body!r}")


class SDKContactState:
    def __init__(self, model):
        self.geom_group = np.array([region(model.body(b).name) if b else -1 for b in model.geom_bodyid])
        self.weight = float(model.body_mass.sum() * abs(model.opt.gravity[2]))
        if self.weight <= 0:
            raise ValueError("Expected a robot with positive weight")

    def fractions(self, model, data):
        import mujoco

        totals = np.zeros(len(GROUPS))
        wrench = np.empty(6)
        for i, c in enumerate(data.contact):
            if c.efc_address < 0:
                continue
            a, b = self.geom_group[c.geom]
            if a == b:
                continue
            # MuJoCo's contact normal points from geom 1 towards geom 2.
            mujoco.mj_contactForce(model, data, i, wrench)
            vertical = wrench[0] * c.frame[2]
            if b >= 0:
                totals[b] += vertical
            if a >= 0:
                totals[a] -= vertical
        return totals / self.weight


class IsaacContactState:
    def __init__(self, env):
        self.sensor = env.scene.sensors["contact_forces"]
        robot = env.scene["robot"]
        names = list(self.sensor.body_names)
        if set(robot.body_names) != set(names) or len(set(names)) != len(names):
            raise ValueError("Contact sensing must cover the named robot links")
        device = robot.device
        mapping = torch.tensor([region(n) for n in names], device=device)
        self.matrix = torch.nn.functional.one_hot(mapping, len(GROUPS)).float()
        self.weight = robot.root_physx_view.get_masses().to(device).sum(-1, keepdim=True) * abs(env.sim.cfg.gravity[2])
        if not torch.isfinite(self.weight).all() or (self.weight <= 0).any():
            raise ValueError("Invalid PM01 weight")

    def fractions(self, normal_forces):
        return (normal_forces[..., 2] @ self.matrix) / self.weight


def measured_contact_loads(env):
    if not hasattr(env, "pm01_contact_state"):
        env.pm01_contact_state = IsaacContactState(env)
    state = env.pm01_contact_state
    return state.fractions(state.sensor.data.net_forces_w).clamp(-2, 2)
