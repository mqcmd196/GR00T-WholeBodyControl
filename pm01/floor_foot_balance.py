"""Horizontal center-of-mass distances to each ankle during a floor rise."""

import numpy as np


def reference_foot_distances(model, qpos):
    import mujoco

    if qpos.ndim != 2 or qpos.shape[1] != model.nq or not np.isfinite(qpos).all():
        raise ValueError("Expected a sequence of complete free-base poses")
    feet = [model.body("LINK_ANKLE_ROLL_" + side).id for side in ("L", "R")]
    distances = np.empty((len(qpos), 2))
    data = mujoco.MjData(model)
    for i, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        distances[i] = np.linalg.norm(data.xpos[feet, :2] - data.subtree_com[0, :2], axis=-1)
    return distances


def table(panel, assets, lift_file, target):
    import joblib
    from pm01.multimotion_audit import MotionAudit
    from pm01.paths import digest, read

    model = MotionAudit(assets).model
    rows = read(panel)["motions"]
    with np.load(lift_file, allow_pickle=False) as lift:
        keys, lengths = lift["keys"], lift["lengths"]
        shape = lift["low"].shape
    if keys.tolist() != [r["key"] for r in rows] or len(set(keys)) != len(rows):
        raise ValueError("COM placement and lift table must use the same training motion order")
    result = np.zeros((*shape, 2), np.float32)
    for i, row in enumerate(rows):
        if row["split"] != "train" or row["family"] != "floor" or digest(row["path"]) != row["sha256"]:
            raise ValueError("Expected hash-verified training floor poses")
        item = joblib.load(row["path"])
        poses = np.concatenate([item[k] for k in ("root_trans_offset", "root_rot", "dof")], axis=1)
        if item["fps"] != 50 or len(poses) != lengths[i] or len(poses) > shape[1]:
            raise ValueError("Unexpected training sample rate or reference length")
        result[i, :len(poses)] = reference_foot_distances(model, poses)
    np.savez_compressed(target, keys=keys, lengths=lengths, distances=result)


def com_ankle_ranges(link_com, ankle_origins, mass_fraction):
    """Two horizontal radii in meters. Translation cancels before the mass average."""
    import torch

    base = ankle_origins[:, :1, :2]
    center = ((link_com[..., :2] - base) * mass_fraction[..., None]).sum(dim=1, keepdim=True)
    return torch.linalg.vector_norm(center - (ankle_origins[..., :2] - base), dim=-1)


class RisePlacement:
    """Modulate vertical ascent credit by agreement with the demonstrated COM placement."""

    def __init__(self, cmd, work, width):
        import torch

        if not np.isfinite(width) or width <= 0:
            raise ValueError("Expected a positive placement tolerance in meters")
        self.width = width
        device = cmd.motion_ids.device
        with np.load(work / "floor-com.npz", allow_pickle=False) as lift, np.load(
            work / "floor-com-ankles.npz", allow_pickle=False
        ) as table:
            if (not np.array_equal(table["keys"], lift["keys"])
                    or not np.array_equal(table["lengths"], lift["lengths"])
                    or table["distances"].shape != (*lift["low"].shape, 2)):
                raise ValueError("Reference placement does not match the lift schedule")
            self.target = torch.as_tensor(table["distances"], device=device)
        self.ankles = [cmd.robot.body_names.index("LINK_ANKLE_ROLL_" + side) for side in ("L", "R")]
        self.sums = torch.zeros(4, dtype=torch.float64, device=device)
        self.counts = torch.zeros(3, dtype=torch.long, device=device)
        self.check_next = True
        self.checks = []

    def apply(self, cmd, key, frame, active, base_credit):
        import torch

        robot = cmd.robot
        weights = cmd.pm01_floor_lift.weights
        actual = com_ankle_ranges(robot.data.body_com_pos_w, robot.data.body_link_pos_w[:, self.ankles], weights)
        if self.check_next:
            view = robot.root_physx_view
            links = view.get_link_transforms()
            offset = view.get_coms()[..., :3].to(links.device)
            # PhysX reports actor-frame orientations in xyzw order and local COM offsets in meters.
            twice_cross = 2 * torch.cross(links[..., 3:6], offset, dim=-1)
            com_world = links[..., :3] + (offset + links[..., 6:7] * twice_cross
                                           + torch.cross(links[..., 3:6], twice_cross, dim=-1))
            raw = com_ankle_ranges(com_world, links[:, self.ankles, :3], weights)
            torch.testing.assert_close(actual, raw, rtol=0, atol=5e-5)
            self.checks.append(float((actual - raw).abs().amax()))
            self.check_next = False
        mse = (actual - self.target[key, frame]).square().mean(-1)
        multiplier = 1 / (1 + mse / self.width**2)
        credit = base_credit * multiplier
        self.counts += torch.stack((active.sum(), (active & (mse >= self.width**2)).sum(), (credit > 0).sum()))
        self.sums += torch.stack(((mse * active).sum(), (multiplier * active).sum(), base_credit.sum(), credit.sum())).double()
        return credit

    def receipt(self):
        active, beyond, positive = self.counts.tolist()
        mse, multiplier, raw, shaped = self.sums.tolist()
        if not (0 < positive <= active and 0 <= beyond <= active and 0 < shaped <= raw and self.checks):
            raise ValueError("Missing measured COM placement on low rising frames")
        return dict(active=active, beyond_width=beyond, positive=positive, width_m=self.width,
                    rms_error_m=(mse / active)**.5, mean_multiplier=multiplier / active,
                    raw_ascent_credit=raw, shaped_ascent_credit=shaped, readback_errors_m=list(self.checks))


def placement_weighted_lift(env, command_name, width):
    from pm01.floor_com_lift import FloorLift
    from pm01.paths import WORK

    cmd = env.command_manager.get_term(command_name)
    if not hasattr(cmd, "pm01_floor_lift"):
        cmd.pm01_floor_lift = FloorLift(cmd)
    if not hasattr(cmd, "pm01_rise_placement"):
        cmd.pm01_rise_placement = RisePlacement(cmd, WORK, width)
    return cmd.pm01_floor_lift.measure(cmd, placement=cmd.pm01_rise_placement)
