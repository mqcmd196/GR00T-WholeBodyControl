"""Infer stationary support during ankle outages in the 50 Hz G1 tracker simulator."""

import numpy as np
from scipy.spatial.transform import Rotation

# Centers of the four collision spheres on each G1 ankle roll link, in metres.
_SOLE = np.array([[-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03], [0.12, 0.03, -0.03], [0.12, -0.03, -0.03]])
_RADIUS = 0.005
_HISTORY = 8
_MAX_GAP = 100


def infer_support(xyz, rotations, valid):
    """Return five poses and their effective flags using only current and past measurements.

    These are the G1 poses in the Z-up world frame produced by tracker_recording.
    The head offset and floor geometry are specific to that simulated input.
    """
    from pm01.headset_reference import validated_poses

    if valid is None:
        raise ValueError("An explicit mask for both ankles is required")
    # Zero hidden positions and replace missing quaternions before any geometry.
    xyz, rotations = validated_poses(xyz, rotations, valid)
    measured = np.asarray(valid)
    available = measured.copy()
    if not len(xyz):
        return xyz, rotations, available
    # The simulated headset lies 35 cm along the torso's local up axis.
    torso = xyz[:, 2] + Rotation.from_quat(rotations[:, 2]).apply([0, 0, -0.35])
    for side in (0, 1):
        sensor = 3 + side
        gaps = np.flatnonzero(~measured[:, side] & np.r_[True, measured[:-1, side]])
        for start in gaps:
            history = slice(start - _HISTORY, start)
            if start < _HISTORY or not measured[history, side].all():
                continue
            rotation = Rotation.from_quat(rotations[history, sensor]).as_matrix()
            centers = xyz[history, sensor, None] + _SOLE @ rotation.transpose(0, 2, 1)
            # A flat, nearly immobile sole is evidence of support, even if a
            # single ankle marker is temporarily stationary in mid-swing.
            if np.max(np.abs(centers[:, :, 2] - _RADIUS)) > 0.02:
                continue
            if np.linalg.norm(centers - centers[-1], axis=-1).max() > 0.01:
                continue
            for t in range(start, min(start + _MAX_GAP, len(xyz))):
                if measured[t, side]:
                    break
                # Invalidate the anchor until a fresh measurement on translation
                # by 35 cm or a 100 ms horizontal speed above 0.6 m/s.
                drift = torso[t, :2] - torso[start - 1, :2]
                motion = torso[t, :2] - torso[t - 5, :2]
                if np.linalg.norm(drift) > 0.35 or np.linalg.norm(motion) > 0.06:
                    break
                xyz[t, sensor] = xyz[start - 1, sensor]
                rotations[t, sensor] = rotations[start - 1, sensor]
                available[t, side] = True
    return xyz, rotations, available
