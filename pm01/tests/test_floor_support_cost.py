from types import SimpleNamespace

import numpy as np
import torch


def test_floor_height_rotates_link_point_and_subtracts_origin():
    from pm01.floor_support_cost import floor_distance
    point = torch.tensor([[[.10, .02, -.05]]]).expand(2, -1, -1)
    pos = torch.tensor([[[7., 8., .05]], [[2., 1., 10.1]]])
    quat = torch.tensor([[[1., 0., 0., 0.]], [[2**-.5, 0., 2**-.5, 0.]]])
    torch.testing.assert_close(floor_distance(point, pos, quat, torch.tensor([0., 10.])),
                               torch.zeros((2, 1)), atol=1e-6, rtol=0)


def test_contact_cost_requires_matched_geometry_and_current_upward_load(tmp_path, monkeypatch):
    from pm01 import floor_support_cost as reward
    monkeypatch.setattr(reward, "WORK", tmp_path)
    np.savez(tmp_path / "floor-support.npz", bodies=["chest"], keys=["rise"],
             points=np.zeros((1, 1, 1, 3), np.float32), active=np.ones((1, 1, 1), bool))
    n = 8
    ref = torch.zeros(n, 1, 3)
    pos = ref.clone()
    ref[3, :, 2] = .016
    pos[4, :, 2] = -.016
    q = torch.zeros(n, 1, 4)
    q[..., 0] = 1.
    forces = torch.zeros(n, 3, 3)
    forces[:, 2, 2] = 11.
    forces[5, 2, 2] = 9.
    forces[6, 2, 2] = -11.
    forces[:, 0, 0] = 5.
    forces[:, 1, 0] = 8.
    history = forces[:, None].repeat(1, 2, 1, 1)
    forces[7, 2, 2] = 0.  # A past impact still counts in the original collision cost.
    cmd = SimpleNamespace(motion_ids=torch.tensor([1, 0, 1, 1, 1, 1, 1, 1], dtype=torch.int32),
                          motion_start_time_steps=torch.zeros(n, dtype=torch.int32),
                          time_steps=torch.tensor([0, 0, 1, 0, 0, 0, 0, 0]),
                          body_pos_w=ref, robot_body_pos_w=pos, body_quat_w=q, robot_body_quat_w=q,
                          motion_lib=SimpleNamespace(curr_motion_keys=["walk", "rise"]),
                          robot=SimpleNamespace(root_physx_view=SimpleNamespace(get_masses=lambda: torch.ones(n, 1)*10)),
                          cfg=SimpleNamespace(body_names=["chest"]))
    sensor = SimpleNamespace(body_names=["elbow", "head", "chest"],
                             data=SimpleNamespace(net_forces_w=forces, net_forces_w_history=history))
    env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda _: cmd),
                          scene=SimpleNamespace(sensors={"contacts": sensor}, env_origins=torch.zeros(n, 3)),
                          sim=SimpleNamespace(cfg=SimpleNamespace(gravity=(0., 0., -10.))))
    cfg = SimpleNamespace(name="contacts", body_ids=[2, 1])
    assert reward.reference_support_contacts(env, 1., cfg).tolist() == [1, 2, 2, 2, 2, 2, 2, 2]
    assert cmd.pm01_floor_support.counts.tolist() == [[5], [4], [1]]
