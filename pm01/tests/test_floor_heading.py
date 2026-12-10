import numpy as np
import torch
from scipy.spatial.transform import Rotation

from pm01.direct_teacher_observations import root_trajectory_features, twist_heading_preview


def test_preview_at_vertical_matches_world_z_twist_and_ignores_world_heading():
    pitch = np.array([89., 90., 91.])
    for heading in (-130., 35.):
        root = Rotation.from_euler("ZYX", np.column_stack((np.full(3, heading), pitch, np.full(3, 28.))), degrees=True)
        q = torch.tensor(root.as_quat(scalar_first=True))
        position = torch.tensor(np.arange(9).reshape(3, 3) / 8.)
        previews = root_trajectory_features(position[None].repeat(3, 1, 1), q[:, None].repeat(1, 3, 1))
        corrected = twist_heading_preview(previews[:, None])[:, 0].numpy()
        for i, (quat, rotation) in enumerate(zip(q.numpy(), root)):
            frame = Rotation.from_rotvec([0., 0., -2 * np.arctan2(quat[3], quat[0])])
            expected = (frame * rotation).as_matrix()[:, :2].reshape(6)
            np.testing.assert_allclose(corrected[i, :, 3:], np.broadcast_to(expected, (3, 6)), atol=1.e-10)
            relative = position.numpy().copy()
            relative[:, :2] -= position[0, :2].numpy()
            np.testing.assert_allclose(corrected[i, :, :3], frame.apply(relative), atol=1.e-10)
        assert np.max(np.abs(np.diff(corrected[:, 0, 3:], axis=0))) < .03


def test_inverted_fallback_and_upright_keep_existing_preview():
    q = torch.tensor([[[0., 1., 0., 0.]], [[1., 0., 0., 0.]]])
    pose = torch.tensor([[[0., 0., .23]], [[0., 0., .71]]])
    preview = root_trajectory_features(pose, q)
    torch.testing.assert_close(twist_heading_preview(preview), preview)
