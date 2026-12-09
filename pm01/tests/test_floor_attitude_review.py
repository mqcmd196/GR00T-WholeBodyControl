import numpy as np
from scipy.spatial.transform import Rotation


def test_tilt_twist_and_upside_down_singularity(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_attitude_review import attitude_angles

    ref = Rotation.from_rotvec([.3, .5, .1])
    swing = Rotation.from_euler("x", .42)
    twist = Rotation.from_euler("z", -.61)
    q = (twist * swing * ref).as_quat(scalar_first=True)
    for sign in (-1, 1):
        angles = attitude_angles(sign * q, ref.as_quat(scalar_first=True))
        np.testing.assert_allclose([angles["tilt"], angles["vertical_twist"]], [.42, .61])
    upside_down = (Rotation.from_euler("x", np.pi) * ref).as_quat(scalar_first=True)
    angles = attitude_angles(upside_down, ref.as_quat(scalar_first=True))
    np.testing.assert_allclose(angles["tilt"], np.pi, atol=1e-7)
    assert angles["vertical_twist"] is None
