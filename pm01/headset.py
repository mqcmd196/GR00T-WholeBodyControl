"""Causal features for a learned three-tracker encoder, shared by simulation and live input."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

# Standing-space inputs are Y up and look along -Z. The learning frame has Z up and +X forward.
TO_ROBOT = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
HISTORY = np.arange(-27, 1, 3)


def measurements(position, rotation, previous=None):
    """Vectorize a contiguous sequence. Every output uses only this and earlier samples."""
    position = np.asarray(position).reshape(-1, 3, 3)
    quat = np.asarray(rotation).reshape(-1, 3, 4)
    n = len(position)
    if len(quat) != n or not np.isfinite(position).all() or not np.isfinite(quat).all():
        raise ValueError("Nonfinite or unpaired headset poses")
    head = position[:, 2]
    forward = Rotation.from_quat(quat[:, 2]).apply([1.0, 0.0, 0.0])
    yaw = np.arctan2(forward[:, 1], forward[:, 0])
    before, angle = (head[0], yaw[0]) if previous is None else previous
    vel = np.diff(np.vstack((before, head)), axis=0) * 50
    rate = np.angle(np.exp(1j * np.diff(np.r_[angle, yaw]))) * 50
    inverse = Rotation.from_euler("z", -yaw)
    frame = Rotation.from_euler("z", np.repeat(-yaw, 3))
    relative = position.copy()
    relative[:, :, :2] -= head[:, None, :2]
    xyz = frame.apply(relative.reshape(-1, 3)).reshape(n, 9)
    rot = (frame * Rotation.from_quat(quat.reshape(-1, 4))).as_matrix()[:, :, :2].reshape(n, 18)
    features = np.column_stack([xyz, rot, inverse.apply(vel), rate]).astype("f")
    return features, (head[-1].copy(), yaw[-1])


def recording(q, virtual):
    base = Rotation.from_quat(np.repeat(q[:, 3:7], 3, axis=0), scalar_first=True)
    xyz = q[:, :3, None].transpose(0, 2, 1) + base.apply(
        virtual["position"].reshape(-1, 3)
    ).reshape(-1, 3, 3)
    quat = (
        (base * Rotation.from_quat(virtual["rotation"].reshape(-1, 4), scalar_first=True))
        .as_quat()
        .reshape(-1, 3, 4)
    )
    features, _ = measurements(xyz, quat)
    return features[np.maximum(0, np.arange(len(q))[:, None] + HISTORY)].reshape(len(q), -1)


class HeadsetStream:
    def __init__(self, scale=1.0):
        self.scale = scale
        self.previous = None
        self.history = deque(maxlen=28)

    def packet(self, position, xyzw):
        xyz = TO_ROBOT.apply(position) * self.scale
        rot = (TO_ROBOT * Rotation.from_quat(xyzw) * TO_ROBOT.inv()).as_quat()
        features, self.previous = measurements(xyz[None], rot[None], self.previous)
        if not self.history:
            self.history.extend([features[0]] * 27)
        self.history.append(features[0])
        return np.asarray(self.history)[27 + HISTORY].ravel()


class RestingHands:
    """Build a moving neutral hand reference so tracked gestures can be added to planned arm swing."""

    def __init__(self, scale=1.0):
        self.stream = HeadsetStream(scale)
        self.initial = None

    def packet(self, positions, xyzw):
        pos = np.asarray(positions)
        rot = Rotation.from_quat(xyzw)
        if self.initial is None:
            self.initial = rot[2]
            self.offset = pos - pos[2]
            self.rotation = rot
        delta = rot[2] * self.initial.inv()
        return self.stream.packet(
            pos[2] + delta.apply(self.offset), (delta * self.rotation).as_quat()
        )
