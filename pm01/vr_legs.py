"""Infer locomotion commands from headset motion and predict the teleop encoder's leg targets."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from pm01.modalities import VRCalibration
from pm01.planner import generate


class HeadsetLegs:
    def __init__(self, planner, neutral, seed=71):
        self.planner = planner
        self.history = deque(maxlen=11)
        self.context = np.repeat(neutral[None], 4, axis=0)
        self.seed = seed
        self.segment = None
        self.cursor = 0

    def update(self, calibrated, head, yaw):
        self.history.append(np.asarray(head).copy())
        if len(self.history) > 1:
            velocity = (self.history[-1][:2] - self.history[0][:2]) / (
                0.02 * (len(self.history) - 1)
            )
        else:
            velocity = np.zeros(2)
        speed = float(np.linalg.norm(velocity))
        moving = speed >= 0.15
        if self.segment is None and not moving:
            return calibrated
        if self.segment is None or self.cursor >= 20:
            if self.segment is not None:
                self.context = self.segment[
                    np.maximum(0, self.cursor - 1 + np.array([-5, -3, -2, 0]))
                ]
            heading = np.arctan2(velocity[1], velocity[0]) if moving else yaw
            self.segment = generate(
                self.planner,
                self.context,
                [(1.5, min(speed, 3.0) if moving else 0.0, heading, yaw)],
                self.seed,
            )
            self.seed += 1
            self.cursor = 0
        future = self.cursor + np.arange(10) * 5
        lower = self.segment[:, 7:19]
        calibrated["lower_q"] = lower[future]
        calibrated["lower_dq"] = np.gradient(lower, 0.02, axis=0)[future]
        self.cursor += 1
        return calibrated


class HeadsetControl:
    def __init__(self, planner=None, seed=71, leg_fit=None):
        self.calibration = VRCalibration()
        self.leg_fit = leg_fit
        if leg_fit is not None:
            from pm01.headset import HeadsetStream

            if planner is not None:
                raise ValueError("Choose one leg source")
            self.trackers = HeadsetStream()
        self.legs = None
        if planner:
            import mujoco
            from pm01.bones_retarget import G1_XML

            neutral = mujoco.MjModel.from_xml_path(str(G1_XML)).qpos0.copy()
            neutral[7:19] = self.calibration.legs[0]
            self.legs = HeadsetLegs(planner, neutral, seed)

    def packet(self, position, quaternion, robot_root):
        cal = self.calibration
        p = cal.packet(position, quaternion, robot_root)
        if self.legs is None and self.leg_fit is None:
            return p
        # Remove travel from the upper-body targets. The headset still supplies vertical motion.
        world = cal.frame.apply(position)
        delta = cal.heading.inv().apply(world[2] - cal.first[2])
        p["position"] -= np.array([*delta[:2], 0.0])
        view = (cal.frame * Rotation.from_quat(quaternion[2]) * cal.frame.inv()).apply([1, 0, 0])
        direction = cal.heading.inv().apply(view)
        yaw = float(np.arctan2(direction[1], direction[0]))
        p["root_wxyz"] = (cal.robot_heading * Rotation.from_euler("z", yaw)).as_quat(
            scalar_first=True
        )
        # Keep tracking points relative to the estimated root heading after a turn.
        facing = Rotation.from_euler("z", yaw)
        p["position"] = facing.inv().apply(p["position"])
        p["rotation"] = (
            facing.inv() * Rotation.from_quat(p["rotation"], scalar_first=True)
        ).as_quat(scalar_first=True)
        if self.leg_fit is not None:
            p["lower_q"], p["lower_dq"] = self.leg_fit.predict(self.trackers.packet(position, quaternion))
            return p
        return self.legs.update(p, delta, yaw)


def tracker_packets(q, virtual, planner, leg_fit=None):
    """Render only world-space hands and headset from mocap. Infer legs from these three poses."""
    control = HeadsetControl(planner, leg_fit=leg_fit)
    frame = control.calibration.frame
    sequence = []
    for i, pose in enumerate(q):
        base = Rotation.from_quat(pose[3:7], scalar_first=True)
        world = pose[:3] + base.apply(virtual["position"][i])
        attitudes = base * Rotation.from_quat(virtual["rotation"][i], scalar_first=True)
        sample = control.packet(
            frame.inv().apply(world), (frame.inv() * attitudes * frame).as_quat(), q[0, 3:7]
        )
        sequence.append(sample)
    return {key: np.stack([sample[key] for sample in sequence]) for key in sequence[0]}
