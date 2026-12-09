import numpy as np
import pytest


def test_witnessed_bank_excludes_partial_starts_and_one_recording(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.lying_pose_command import witnessed_bank

    motions = [dict(key=k, source=k + ".csv") for k in ("side", "prone", "supine")]
    cases = [
        dict(clip=m["key"], controller="teacher", seed=s, delay_ms=d, damping=g, floor_start=True,
             early_peak_nonfoot_load_n={"LINK_ELBOW_END_R": 90}, early_peak_nonfoot_weight_fraction=0.3,
             strict_hold=(m["key"] != "supine" or d == 0))
        for m in motions for s in (0, 42) for g in ("nominal", "sdk") for d in (0, 20, 40)
    ]
    assert witnessed_bank(dict(cases=cases), motions, [0, 42]) == motions[:2]
    with pytest.raises(ValueError, match="two training recordings"):
        witnessed_bank(dict(cases=cases), [motions[0], motions[2]], [0, 42])


def test_world_alignment_preserves_tilt_height_joints_and_body_geometry(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from scipy.spatial.transform import Rotation
    from pm01.lying_pose_command import align_command

    n = 25
    tilt = Rotation.from_euler("y", 73, degrees=True)
    yaw = Rotation.from_euler("z", -80, degrees=True)
    quat = np.tile(tilt.as_quat(scalar_first=True).astype("f"), (n, 1))
    root = np.tile(np.array([4., 8., 0.2], dtype="f"), (n, 1))
    root[:, 0] += np.linspace(0., 0.5, n)
    bod = root[:, None, :] + np.array([0., 0.3, -0.1], dtype="f")
    ref = dict(root_quat_w=quat, body_quat_w=quat[:, None, :], root_pos_w=root, body_pos_w=bod,
               dof_pos=np.zeros((n, 24), dtype="f"), dof_vel=np.ones((n, 24), dtype="f"),
               body_lin_vel_w=np.zeros_like(bod), body_ang_vel_w=np.zeros_like(bod),
               future=np.minimum(np.arange(n)[:, None] + 5 * np.arange(10), n-1),
               root_features=np.zeros((n, 90), dtype="f"))
    result = align_command(ref, np.array([-2., 3., 0.1]), yaw * tilt)
    assert len(result["root_pos_w"]) == n + 100
    np.testing.assert_allclose(result["root_pos_w"][0], [-2., 3., 0.2])
    np.testing.assert_allclose(result["body_pos_w"][:n, 0] - result["root_pos_w"][:n],
                               yaw.apply(bod[:, 0] - root), atol=3e-7)
    np.testing.assert_allclose(result["dof_pos"][:n], ref["dof_pos"])
    np.testing.assert_allclose(result["dof_vel"][:n], ref["dof_vel"])
    np.testing.assert_allclose(result["dof_vel"][n:], 0.)
