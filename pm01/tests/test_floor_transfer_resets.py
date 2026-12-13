from types import SimpleNamespace

import pytest
import torch

from pm01.floor_transfer_resets import NeighborFloorStarts


def setup_sampler():
    n = 400
    ids = torch.arange(n)
    joints = torch.zeros(n, 2)
    root = torch.tensor([1.0, 0, 0, 0]).repeat(n, 1)
    limits = torch.tensor([[-1.0, 1.0], [-0.5, 0.5]]).repeat(n, 1, 1)
    sim = SimpleNamespace(
        get_dof_positions=lambda: joints,
        get_root_transforms=lambda: torch.cat((torch.zeros(n, 3), -root[:, [1, 2, 3, 0]]), 1),
    )
    motion = ids % 4
    phase = (ids >= 300).long()
    command = SimpleNamespace(
        motion_ids=motion,
        motion_start_time_steps=phase,
        time_steps=phase * 0,
        motion_lib=SimpleNamespace(curr_motion_keys=["a", "b", "c", "d"]),
        robot=SimpleNamespace(
            data=SimpleNamespace(soft_joint_pos_limits=limits), joint_names=["x", "y"], root_physx_view=sim
        ),
    )
    variants = [
        dict(
            donor=key,
            donor_source=key,
            target_source=key + "2",
            fraction=0.5,
            joint_delta=[1.5, 0.25],
            local_rotation_wxyz=[0.5, 0.5, 0.5, 0.5],
        )
        for key in ("a", "b")
    ]
    proof = dict(split="train", ready=True, joint_names=["y", "x"], variants=variants)
    return NeighborFloorStarts(command, proof), ids, root, joints


def test_only_supported_stationary_phase_and_named_joints_are_modified():
    sampler, ids, root, joints = setup_sampler()
    selected_ids = ids[10:]
    sampler.adjust(selected_ids, root, joints)
    sampler.verify_write()
    changed = joints.any(dim=1)
    assert ((ids % 4 < 2) & (ids >= 10) & (ids < 300))[changed].all()
    assert (joints[changed] == torch.tensor([0.25, 0.5])).all()
    torch.testing.assert_close(root[changed], torch.full_like(root[changed], 0.5))
    receipt = sampler.receipt()
    assert receipt["eligible"] == 144
    assert min(receipt["counts"]) > 0
    assert 0 < changed.sum() == receipt["clamped"] == sum(receipt["counts"]) < receipt["eligible"]
    assert receipt["readbacks"][0]["quat_error"] == 0


def test_readback_detects_unapplied_pose():
    sampler, ids, root, joints = setup_sampler()
    sampler.adjust(ids, root, joints)
    joints.zero_()
    with pytest.raises(RuntimeError, match="readback"):
        sampler.verify_write()
