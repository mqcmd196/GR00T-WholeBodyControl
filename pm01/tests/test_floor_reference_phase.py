import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from pm01.floor_reference_phase import evaluate_gate, phase_path, pose_cost


def test_phase_path_preserves_endpoints_and_has_bounded_local_speed():
    n = 15
    tick = np.arange(n)
    target = np.interp(tick, [0, 4, 12, 14], [0, 8, 12, 14])
    path, score = phase_path(np.abs(tick[None, :] - target[:, None]))
    np.testing.assert_array_equal(path, target)
    assert score < np.abs(target - tick).mean()
    assert set(np.diff(path)) <= {0.5, 1, 2}
    np.testing.assert_array_equal(phase_path(np.zeros((n, n)))[0], tick)


def test_pose_cost_reproduces_sdk_alignment_and_vertical_error():
    n = 4
    root = np.tile([0.0, 0.0, 0.7], (n, 1))
    body = np.tile([[0.2, 0.1, 0.01], [0.2, -0.1, 0.01], [0.0, 0.3, 0.6], [0.0, -0.3, 0.6]], (n, 1, 1))
    quat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    native = dict(root_pos_w=root, root_quat_w=quat, body_pos_w=body, dof_pos=np.zeros((n, 24)))
    terms = OmegaConf.create(
        {
            k: {"params": {"threshold": v}}
            for k, v in [
                ("anchor_pos", 0.15),
                ("ee_body_pos", 0.15),
                ("foot_pos_xyz", 0.2),
                ("anchor_ori_full", 0.2),
            ]
        }
    )
    np.testing.assert_array_equal(pose_cost(native, native, list(range(4)), terms), 0)
    yaw = Rotation.from_euler("z", 0.12)
    candidate = dict(
        native,
        root_quat_w=np.tile(yaw.as_quat(scalar_first=True), (n, 1)),
        body_pos_w=yaw.apply(body.reshape(-1, 3)).reshape(body.shape),
    )
    np.testing.assert_allclose(pose_cost(native, candidate, list(range(4)), terms), 0.12**2 / 0.2)
    candidate["body_pos_w"][..., 2] += 0.25
    np.testing.assert_allclose(pose_cost(native, candidate, list(range(4)), terms), 0.25 / 0.15)


def test_success_in_functional_command_does_not_qualify_native_imitation():
    def make(c):
        return dict(
            checks=[
                dict(
                    seed=s,
                    delay_ms=ms,
                    baseline=dict(task_hold=False, native_hold=False),
                    matched=dict(task_hold=c, native_hold=False),
                )
                for s in (1, 2)
                for ms in (0, 40)
            ]
        )

    res = {"one": make(True), "two": make(True)}
    assert evaluate_gate(res, "matched", "task_hold", ["baseline"])["eligible"]
    assert not evaluate_gate(res, "matched", "native_hold", ["baseline"])["eligible"]
    res["three"] = make(False)
    res["three"]["checks"][0]["baseline"]["task_hold"] = True
    assert not evaluate_gate(res, "matched", "task_hold", ["baseline"])["eligible"]
