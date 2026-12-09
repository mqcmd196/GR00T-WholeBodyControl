"""Bounded virtual support on the pelvis during the early part of floor teacher training."""

import torch


def assistance_scale(update):
    """Local rollout index, one-based. The second half of a 2400-update trial is unassisted."""
    if update < 1:
        raise ValueError("Expected a positive rollout number")
    return max(0., min(1., (1200 - update) / 600.))


def pelvis_wrench(z, target_z, vz, target_vz, quat, target_quat, omega, target_omega, weight, enabled, scale):
    """World-frame force (N) and tilt torque (Nm); wxyz unit quaternions and SI units."""
    active = enabled & (z < .45) & (target_z < .45)
    gain = torch.where(active, weight * scale, 0.)
    force = torch.zeros_like(omega)
    force[..., 2] = (3. * (target_z - z) + .12 * (target_vz - vz)).clamp(0., .40) * gain
    # Vector part of target * inverse(measured), in world axes, with the shortest quaternion sign.
    w, v = quat[..., :1], quat[..., 1:]
    rw, rv = target_quat[..., :1], target_quat[..., 1:]
    vector = w * rv - rw * v - torch.linalg.cross(rv, v)
    sign = torch.where((quat * target_quat).sum(-1, keepdim=True) < 0., -1., 1.)
    tilt = .50 * sign * vector[..., :2] + .025 * (target_omega - omega)[..., :2]
    norm = tilt.norm(dim=-1, keepdim=True)
    torque = torch.zeros_like(omega)
    torque[..., :2] = tilt * (.12 / norm.clamp_min(.12)) * gain.unsqueeze(-1)
    return force, torque


class TrainingPelvisSupport:
    """Compose a one-substep external wrench on the root link of selected training motions."""

    def __init__(self, wrapped, motions, first_update):
        self.env = wrapped.env
        self.cmd = wrapped.motion_command
        self.robot = self.env.scene["robot"]
        self.composer = self.robot.instantaneous_wrench_composer
        keys = list(self.cmd.motion_lib.curr_motion_keys)
        if not motions or not motions <= set(keys) or self.cmd.cfg.anchor_body != "LINK_BASE":
            raise ValueError("The floor support needs its training motions and the pelvis anchor")
        self.body = self.robot.body_names.index("LINK_BASE")
        device = self.cmd.motion_ids.device
        self.body_ids = torch.tensor([self.body], device=device, dtype=torch.int32)
        self.selected = torch.tensor([k in motions for k in keys], device=device)
        self.weight = self.robot.root_physx_view.get_masses().sum(-1).to(device) * abs(self.env.sim.cfg.gravity[2])
        self.substeps = self.env.cfg.decimation
        self.frames = self.physics_steps = 0
        self.applied = torch.zeros((), device=device, dtype=torch.long)
        self.peak = self.weight.new_zeros(2)
        self.readback = None
        self.capture_readback = True
        self.scale = assistance_scale(first_update)
        self.force = self.torque = None

    def prepare(self):
        self.frames += self.weight.numel()
        if self.scale == 0:
            return
        cmd, data = self.cmd, self.robot.data
        origin = self.env.scene.env_origins[:, 2]
        self.force, self.torque = pelvis_wrench(
            data.root_link_pos_w[:, 2] - origin, cmd.anchor_pos_w[:, 2] - origin,
            data.root_link_lin_vel_w[:, 2], cmd.anchor_lin_vel_w[:, 2],
            data.root_link_quat_w, cmd.anchor_quat_w, data.root_link_ang_vel_w, cmd.anchor_ang_vel_w,
            self.weight, self.selected[cmd.motion_ids.long()], self.scale,
        )
        magnitudes = torch.stack((self.force.norm(dim=-1), self.torque.norm(dim=-1)), dim=-1)
        self.applied += magnitudes.amax(dim=-1).gt(0.).sum()
        self.peak = torch.maximum(self.peak, (magnitudes / self.weight[:, None]).amax(dim=0))

    def apply(self):
        self.physics_steps += 1
        if self.scale:
            self.composer.add_forces_and_torques(
                forces=self.force[:, None, :], torques=self.torque[:, None, :], body_ids=self.body_ids, is_global=True
            )
        if self.capture_readback:
            from isaaclab.utils.math import quat_apply

            q = self.robot.data.root_link_quat_w
            actual = [quat_apply(q, value[:, self.body]) for value in
                      (self.composer.composed_force_as_torch, self.composer.composed_torque_as_torch)]
            expected = [self.force, self.torque] if self.scale else [torch.zeros_like(x) for x in actual]
            for observed, requested in zip(actual, expected):
                torch.testing.assert_close(observed, requested, rtol=1e-4, atol=1e-3)
            self.readback = [float(x.norm(dim=-1).max()) for x in actual]
            self.capture_readback = False

    def install(self):
        term = self.env.action_manager.get_term("joint_pos")
        process, apply = term.process_actions, term.apply_actions

        def process_actions(actions):
            process(actions)
            self.prepare()

        def apply_actions():
            apply()
            self.apply()

        term.process_actions, term.apply_actions = process_actions, apply_actions

    def receipt(self):
        if self.readback is None or self.physics_steps * self.weight.numel() != self.frames * self.substeps:
            raise RuntimeError("Incomplete per-substep pelvis wrench accounting")
        return dict(scale=self.scale, control_frames=self.frames, applied_frames=int(self.applied),
                    physics_steps=self.physics_steps, environments=len(self.weight), substeps=self.substeps,
                    peak_force_and_torque_per_weight=self.peak.tolist(), last_checked_wrench_max=self.readback)
