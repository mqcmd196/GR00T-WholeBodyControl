from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_stationary_clearance_uses_named_joints_and_physx_link_pose(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    import pm01.floor_clearance_reset as module

    # Asymmetric points distinguish the joint order and the quaternion convention.
    def floor(poses):
        from scipy.spatial.transform import Rotation
        z_axis = Rotation.from_quat(poses[:, 3:7], scalar_first=True).as_matrix()[:, 2]
        return (poses[:, 2] - .30 + z_axis[:, 0] * .12 - poses[:, 7] * .1)[:, None]

    names = ["a", "b"]
    model = SimpleNamespace(njnt=3, joint=lambda j: SimpleNamespace(name=names[j-1]))
    monkeypatch.setattr(module, "MotionAudit", lambda _: SimpleNamespace(model=model, floor_heights=floor))
    monkeypatch.setattr(module, "read", lambda _: {"targets": {"lying": {"2": .002}}})
    env = SimpleNamespace(scene=SimpleNamespace(env_origins=torch.tensor([[2., 0., 1.]]*3)))
    joints = torch.tensor([[.3, -.5]]*3)
    view = SimpleNamespace(get_dof_positions=lambda: joints)
    robot = SimpleNamespace(joint_names=["b", "a"], root_physx_view=view)
    cmd = SimpleNamespace(robot=robot, _env=env, motion_lib=SimpleNamespace(curr_motion_keys=["walk","lying"]),
                          motion_ids=torch.tensor([1,0,1]), motion_start_time_steps=torch.tensor([2,2,4]),
                          time_steps=torch.zeros(3,dtype=torch.int32))
    probe = module.FloorClearanceReset(cmd, tmp_path)
    position = torch.tensor([[2., 0., 1.2]]*3)
    quaternion = torch.tensor([[.8, 0., .6, 0.]]*3)
    original = position.clone()
    def roots():
        return torch.cat([position, quaternion[:, [1,2,3,0]]],dim=1)
    view.get_root_transforms = roots
    probe.adjust(torch.arange(3),position,quaternion,joints)
    torch.testing.assert_close(position[1:], original[1:])
    torch.testing.assert_close(position[:,:2], original[:,:2])
    probe.verify_write()
    receipt=probe.receipt()
    assert receipt["counts"]==[0,1] and receipt["raw_below_minus_5mm"]==1
    assert abs(receipt["readbacks"][0]["min_m"]-.002)<1.e-6
    probe.check_next=True
    probe.adjust(torch.arange(3),position,quaternion,joints)
    position[0,2]+=.02
    with pytest.raises(RuntimeError,match="PhysX"):
        probe.verify_write()
