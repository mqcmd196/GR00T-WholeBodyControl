from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from pm01.walk_source_pose import compare_clip


def test_calibrated_bvh_time_and_axes_match_50hz_target():
    axes = Rotation.from_matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    offset = Rotation.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True)
    # Advance one degree per source frame, starting the scored sequence at raw frame 12.
    raw_rot = axes.inv() * Rotation.from_euler("x", np.arange(25), degrees=True) * offset.inv()
    raw = SimpleNamespace(bones=["Hips"], quats=raw_rot.as_quat(scalar_first=True)[:, None])
    times = 12 + np.arange(20) * 30 / 50
    robot = Rotation.from_euler("x", times, degrees=True).as_quat(scalar_first=True)
    robot[::2] *= -1
    rec = dict(key="walk", source="walk.bvh", start_frame=12, split="train", sha256="fixture")
    pose = compare_clip(dict(fps=50, root_rot=robot), rec, raw, offset)
    assert pose["pelvis_error_p95_deg"] < 1e-10
    np.testing.assert_allclose(pose["intended_tilt_first_2s_deg"], np.median(times))
    fixed = np.tile([1.0, 0, 0, 0], (len(robot), 1))
    mismatch = compare_clip(dict(fps=50, root_rot=fixed), rec, raw, offset)
    np.testing.assert_allclose(mismatch["pelvis_error_median_deg"], np.median(times))
