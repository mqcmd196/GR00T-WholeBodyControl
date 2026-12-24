import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pm01.ankle_support_memory import infer_support


def poses(n=120):
    positions = np.zeros((n, 5, 3))
    positions[:, 2, 2] = 1.4
    positions[:, 3:, 1] = [0.1, -0.1]
    positions[:, 3:, 2] = 0.035
    rotations = np.tile([0.0, 0.0, 0.0, 1.0], (n, 5, 1))
    return positions, rotations, np.ones((n, 2), dtype=bool)


def test_alternating_support_never_reads_masked_values_or_future_packets():
    p, q, valid = poses()
    valid[18:43, 1] = False
    valid[43:109, 0] = False
    valid[66:88, 1] = False
    p[109:, 3, 0] = 0.2
    p[:, 3:][~valid] = np.nan
    q[:, 3:][~valid] = np.nan
    pos, rot, effective = infer_support(p, q, valid)
    assert effective.all()
    assert np.isnan(p[:, 3:][~valid]).all()
    assert np.isfinite(pos).all() and np.isfinite(rot).all()
    assert not valid[80].any()
    assert pos[108, 3, 0] == 0 and pos[109, 3, 0] == 0.2
    for cut in [7, 43, 46, 71, 103, 109]:
        prefix = infer_support(p[:cut], q[:cut], valid[:cut])
        for full, part in zip((pos, rot, effective), prefix, strict=True):
            np.testing.assert_array_equal(full[:cut], part)


def test_support_expires_and_requires_new_observations():
    p, q, valid = poses(130)
    valid[8:111, 0] = False
    valid[113:, 0] = False
    _, _, m = infer_support(p, q, valid)
    assert m[8:108, 0].all() and not m[108:111, 0].any() and not m[113:, 0].any()
    assert m[:, 1].all()


@pytest.mark.parametrize("cause", ["elevated", "tilted", "sliding", "limited_history"])
def test_unconfirmed_support_stays_missing(cause):
    p, q, valid = poses()
    valid[20:40, 0] = False
    if cause == "elevated":
        p[:, 3, 2] = 0.25
    if cause == "tilted":
        q[:, 3] = Rotation.from_euler("y", 30, degrees=True).as_quat()
    if cause == "sliding":
        p[12:20, 3, 0] = np.linspace(0, 0.03, 8)
    if cause == "limited_history":
        valid[:15, 0] = False
    _, _, effective = infer_support(p, q, valid)
    np.testing.assert_array_equal(effective, valid)


def test_release_on_trunk_motion_latches_until_measurement():
    p, q, valid = poses()
    valid[20:110] = False
    p[28:40, 2, 0] = 0.12
    _, _, m = infer_support(p, q, valid)
    assert m[:28].all() and not m[28:110].any() and m[110:].all()


def test_head_rotation_about_stationary_torso_is_not_a_step():
    p, q, valid = poses()
    valid[20:80] = False
    r = Rotation.from_euler("y", 45, degrees=True)
    q[22:60, 2] = r.as_quat()
    p[22:60, 2] += r.apply([0, 0, 0.35]) - [0, 0, 0.35]
    assert infer_support(p, q, valid)[2].all()
