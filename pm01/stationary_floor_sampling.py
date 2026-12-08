"""Choose measured training floor phases for a fraction of physical resets at rest."""

import torch


class StationaryFloorStarts:
    def __init__(self, keys, frame_counts, phases, probability, device):
        if not phases or set(phases) - set(keys) or not 0 < probability <= 1:
            raise ValueError("Expected measured floor phases among the active motion keys")
        self.probability = probability
        self.keys = list(keys)
        width = max(len(v) for v in phases.values())
        self.frames = torch.zeros((len(keys), width), device=device, dtype=torch.long)
        self.sizes = torch.zeros(len(keys), device=device, dtype=torch.long)
        for i, name in enumerate(keys):
            if name not in phases:
                continue
            starts = sorted(set(phases[name]))
            if not starts or any(type(v) is not int or v < 0 or v >= frame_counts[i] for v in starts):
                raise ValueError(f"Invalid floor phase in {name}")
            self.sizes[i] = len(starts)
            self.frames[i, : len(starts)] = self.frames.new_tensor(starts)
        self.counts = torch.zeros_like(self.frames)
        self.verified = []
        self.check_next_write = True

    def sample(self, env_ids, motion_ids, times):
        sizes = self.sizes[motion_ids]
        chosen = (sizes > 0) & (torch.rand(sizes.shape, device=times.device) < self.probability)
        keys = motion_ids[chosen]
        slots = (torch.rand(keys.shape, device=times.device) * sizes[chosen]).long()
        out = times.clone()
        out[chosen] = self.frames[keys, slots].to(dtype=times.dtype)
        self.counts.index_put_((keys, slots), torch.ones_like(slots), accumulate=True)
        return out, torch.as_tensor(env_ids, device=times.device)[chosen]

    def verify_write(self, robot, env_ids):
        if not self.check_next_write or len(env_ids) == 0:
            return
        view = robot.root_physx_view
        root = view.get_root_velocities()[env_ids]
        joints = view.get_dof_velocities()[env_ids]
        if (
            not torch.isfinite(root).all()
            or not torch.isfinite(joints).all()
            or root.abs().amax() > 1e-5
            or joints.abs().amax() > 1e-5
        ):
            raise RuntimeError("Stationary reset velocities disagree with the PhysX articulation")
        self.verified.append(
            dict(envs=len(env_ids), root_max=float(root.abs().max()), joints_max=float(joints.abs().max()))
        )
        self.check_next_write = False
