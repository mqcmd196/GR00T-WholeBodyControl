"""Vary stationary teacher resets using neighboring poses verified in SDK training rollouts."""

import torch

from gear_sonic.isaac_utils.rotations import quat_mul_norm


class NeighborFloorStarts:
    def __init__(self, command, proof):
        if proof.get("split") != "train" or not proof.get("ready"):
            raise ValueError("Neighbor starts require verified SDK training rollouts")
        self.cmd = command
        self.variants = variants = proof["variants"]
        if any(len({v[k] for v in variants}) < 2 for k in ("donor_source", "target_source")):
            raise ValueError("Neighbor poses must span two donor and recipient recordings")
        robot_names = list(command.robot.joint_names)
        names = proof["joint_names"]
        if len(set(names)) != len(names) or sorted(names) != sorted(robot_names):
            raise ValueError("Joint names in the SDK proof and simulator must match")
        device = command.motion_ids.device
        keys = list(command.motion_lib.curr_motion_keys)
        by_motion = [[] for _ in keys]
        for i, variant in enumerate(variants):
            if variant["fraction"] not in (0.25, 0.5) or variant["donor_source"] == variant["target_source"]:
                raise ValueError("Invalid cross-recording intermediate pose")
            by_motion[keys.index(variant["donor"])].append(i)
        self.lengths = torch.tensor([len(v) for v in by_motion], device=device)
        self.first = self.lengths.cumsum(0) - self.lengths
        self.indices = torch.tensor([i for group in by_motion for i in group], device=device)
        joints = torch.tensor([v["joint_delta"] for v in variants], device=device, dtype=torch.float32)
        self.rotations = torch.tensor(
            [v["local_rotation_wxyz"] for v in variants], device=device, dtype=torch.float32
        )
        if (
            joints.shape != (len(variants), len(names))
            or not joints.isfinite().all()
            or self.rotations.shape != (len(variants), 4)
            or not torch.allclose(
                self.rotations.norm(dim=1), torch.ones_like(self.rotations[:, 0]), atol=1e-5
            )
        ):
            raise ValueError("Invalid SDK joint offsets or unit quaternions")
        self.deltas = joints[:, [names.index(name) for name in robot_names]]
        self.rng = torch.Generator(device=device).manual_seed(336029)
        self.counts = torch.zeros_like(self.indices)
        self.eligible = 0
        self.clamped = torch.zeros((), device=device, dtype=torch.long)
        self.max_delta = joints.new_zeros(())
        self.pending = None
        self.check_next = True
        self.readbacks = []

    def adjust(self, stationary_ids, root, joints):
        ids = torch.as_tensor(stationary_ids, device=root.device, dtype=torch.long)
        cmd = self.cmd
        phase = cmd.motion_start_time_steps[ids] + cmd.time_steps[ids]
        ids = ids[(phase == 0) & (self.lengths[cmd.motion_ids[ids]] > 0)]
        self.eligible += len(ids)
        draw = torch.rand((len(ids), 2), device=root.device, generator=self.rng)
        selected = draw[:, 0] < 0.5
        ids = ids[selected]
        if not len(ids):
            return
        motion = cmd.motion_ids[ids]
        slot = self.first[motion] + (self.lengths[motion] * draw[selected, 1]).long()
        variant = self.indices[slot]
        initial = joints[ids]
        desired = initial + self.deltas[variant]
        limits = cmd.robot.data.soft_joint_pos_limits[ids]
        actual = torch.clamp(desired, limits[..., 0], limits[..., 1])
        q = root[ids]
        local = self.rotations[variant]
        root[ids] = quat_mul_norm(q, local, False)
        joints[ids] = actual
        self.counts.index_add_(0, variant, torch.ones_like(variant))
        self.clamped += (desired != actual).any(1).sum()
        self.max_delta = torch.maximum(self.max_delta, (actual - initial).abs().max())
        if self.check_next:
            self.pending = ids, root[ids], actual

    def verify_write(self):
        if self.pending is None:
            return
        ids, root, joints = self.pending
        view = self.cmd.robot.root_physx_view
        quat = view.get_root_transforms()[ids][:, [6, 3, 4, 5]]
        sign = torch.where((root * quat).sum(1, keepdim=True) < 0, -1, 1)
        rotation_error = (quat * sign - root).abs().max().item()
        joint_error = (view.get_dof_positions()[ids] - joints).abs().max().item()
        if not (rotation_error <= 1e-5 and joint_error <= 1e-5):
            raise RuntimeError(
                f"Neighbor reset readback error (quaternion {rotation_error}, joints {joint_error})"
            )
        self.readbacks.append(dict(count=len(ids), quat_error=rotation_error, joint_error_rad=joint_error))
        self.pending = None
        self.check_next = False

    def receipt(self):
        return dict(
            eligible=self.eligible,
            counts=self.counts.tolist(),
            clamped=self.clamped.item(),
            max_joint_change_rad=self.max_delta.item(),
            readbacks=self.readbacks,
        )
