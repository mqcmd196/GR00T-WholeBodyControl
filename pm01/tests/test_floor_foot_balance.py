from types import SimpleNamespace

import numpy as np
import torch

from pm01.floor_foot_balance import RisePlacement, com_ankle_ranges


def test_horizontal_placement_uses_mass_and_is_rigid_motion_invariant():
    com = torch.tensor([[[0., 0., 5.], [0., 4., 0.]]])
    ankles = torch.tensor([[[0., 1., 0.], [4., 3., 2.]]])
    mass = torch.tensor([[.25, .75]])
    expected = torch.tensor([[2., 4.]])
    torch.testing.assert_close(com_ankle_ranges(com, ankles, mass), expected)
    rotate = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    shift = torch.tensor([12., -7., 3.])
    torch.testing.assert_close(com_ankle_ranges(com @ rotate + shift, ankles @ rotate + shift, mass), expected)


def test_placement_reward_uses_reference_and_leaves_nonrising_frames_at_zero(tmp_path):
    keys = ["clip"]
    np.savez(tmp_path / "floor-com.npz", keys=keys, lengths=[2], low=[[True, True]])
    np.savez(tmp_path / "floor-com-ankles.npz", keys=keys, lengths=[2],
             distances=np.array([[[.5, .5], [.6, .6]]], dtype=np.float32))
    links = torch.zeros(3, 2, 7)
    links[:, 1, 0] = links[:, :, -1] = 1
    robot = SimpleNamespace(body_names=["LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"],
                            data=SimpleNamespace(body_com_pos_w=links[..., :3], body_link_pos_w=links[..., :3]),
                            root_physx_view=SimpleNamespace(get_link_transforms=lambda: links,
                                                            get_coms=lambda: torch.zeros_like(links)))
    cmd = SimpleNamespace(motion_ids=torch.zeros(3, dtype=torch.long), robot=robot,
                          pm01_floor_lift=SimpleNamespace(weights=torch.full((3, 2), .5)))
    placement = RisePlacement(cmd, tmp_path, .10)
    paid = placement.apply(cmd, cmd.motion_ids, torch.tensor([0, 1, 1]), torch.tensor([True, True, False]),
                           torch.tensor([1., .8, 0.]))
    torch.testing.assert_close(paid, torch.tensor([1., .4, 0.]))
    measured = placement.receipt()
    assert measured["active"] == measured["positive"] == 2 and measured["readback_errors_m"] == [0.]


def test_later_entry_uses_first_low_crossing_before_upright():
    from pm01.floor_ascent_entry import ascent_entry

    assert ascent_entry(np.array([.25]*5 + [.33, .36, .44, .70])) == 6
    assert ascent_entry(np.array([.25, .37, .39, .45, .70])) is None
    assert ascent_entry(np.array([.25]*6 + [.46, .70])) is None
    assert ascent_entry(np.array([.25]*6 + [.40, .52])) is None
