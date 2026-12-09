import torch

from pm01.floor_assistance import assistance_scale, pelvis_wrench


def test_curriculum_release_is_exact():
    assert [assistance_scale(i) for i in (1,600,900,1199,1200,1800,2400)] == [1.,1.,.5,1/600,0.,0.,0.]


def test_support_only_lifts_below_gate_with_bounded_tilt_torque():
    z = torch.tensor([.05,.05,.45,.05,.05])
    target = torch.tensor([.40,.40,.40,.45,.40])
    vz = torch.zeros_like(z)
    quat = torch.tensor([[1.,0.,0.,0.]]).repeat(5,1)
    ref = torch.tensor([[.5,.5,-.5,.5]]).repeat(5,1)
    ref[1] *= -1
    omega = torch.zeros(5,3)
    enabled = torch.tensor([1,1,1,1,0], dtype=torch.bool)
    args = (z,target,vz,vz,quat,ref,omega,omega,torch.full_like(z,300.),enabled)
    force, torque = pelvis_wrench(*args,1.)
    assert torch.equal(force[:2,2], torch.tensor([120.,120.]))
    assert not force[:,:2].any() and not torque[:,2].any()
    assert torque[0,0] > 0 and torque[0,1] < 0
    torch.testing.assert_close(torque[0],torque[1])
    torch.testing.assert_close(torque[0].norm(),torch.tensor(36.))
    assert not torque[2:].any() and not force[2:].any()
    zero = pelvis_wrench(*args,0.)
    assert all(not v.any() for v in zero)
