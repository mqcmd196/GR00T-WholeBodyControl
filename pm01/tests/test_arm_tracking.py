import numpy as np
import pytest
import torch

from pm01.arm_tracking import ArmHeight, extract


def test_pm01_chain_matches_sdk_and_corrects_only_arm_actions(monkeypatch, tmp_path):
    import os
    from pathlib import Path

    mujoco = pytest.importorskip("mujoco")
    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.paths import SDK

    if not (Path(SDK) / "assets/resource/pm01_edu.xml").exists():
        pytest.skip("Set PM01_SDK or prepare a simulation workspace")
    from pm01.evaluate import SDKWalk, settings

    sdk = SDKWalk(settings())
    arm = ArmHeight(extract(sdk), 0.65)
    data = mujoco.MjData(sdk.m)
    rng = np.random.default_rng(17)
    for _ in range(8):
        q = rng.uniform(-0.4, 0.4, 24)
        data.qpos[sdk.q] = q
        mujoco.mj_forward(sdk.m, data)
        rotation = data.xmat[sdk.base].reshape(3, 3)
        target = (data.xpos[sdk.ee] - data.xpos[sdk.base]) @ rotation
        tip, jacobian = arm.kinematics(torch.tensor(q, dtype=torch.float32))
        np.testing.assert_allclose(tip, target, atol=1e-6)
        for index, body in enumerate(sdk.ee):
            jac = np.zeros((3, sdk.m.nv))
            mujoco.mj_jacBody(sdk.m, data, jac, None, body)
            expected = (rotation.T @ jac[:, sdk.dq[arm.index[index]]]).T
            np.testing.assert_allclose(jacobian[index], expected, atol=1e-6)

    measured = torch.zeros(4, 1, 780)
    measured[..., -1] = -1
    token = torch.zeros(4, 1, 631)
    token[..., 481:487] = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    token[..., 1:25] = arm.offset
    torch.testing.assert_close(arm(dict(actor_obs=measured, tokenizer=token)), torch.zeros(4, 1, 24))
    token[..., 1:25] += torch.randn(4, 1, 24, generator=torch.Generator().manual_seed(3))
    correction = arm(dict(actor_obs=measured, tokenizer=token))
    non_arm = [i for i, name in enumerate(sdk.names) if "SHOULDER" not in name and "ELBOW" not in name]
    assert torch.count_nonzero(correction[..., non_arm]) == 0
    assert torch.count_nonzero(correction) > 0
    assert (correction.abs() * arm.scale <= 0.350001).all()
