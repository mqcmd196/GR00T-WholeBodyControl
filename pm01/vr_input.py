"""Send local three-point tracking data to the PM01 simulator as 50 Hz JSON lines."""

import argparse
import json
import math
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation


def sample_steamvr(runtime, system):
    hands = [
        system.getTrackedDeviceIndexForControllerRole(role)
        for role in (
            runtime.TrackedControllerRole_LeftHand,
            runtime.TrackedControllerRole_RightHand,
        )
    ]
    devices = [*hands, runtime.k_unTrackedDeviceIndex_Hmd]
    poses = system.getDeviceToAbsoluteTrackingPose(
        runtime.TrackingUniverseStanding, 0, runtime.k_unMaxTrackedDeviceCount
    )
    if any(
        i >= len(poses) or not poses[i].bDeviceIsConnected or not poses[i].bPoseIsValid
        for i in devices
    ):
        raise RuntimeError(
            "Standing-space tracking requires a valid left hand, right hand and headset"
        )
    matrices = np.array([poses[i].mDeviceToAbsoluteTracking.m for i in devices], dtype=float)
    return matrices[:, :, 3], Rotation.from_matrix(matrices[:, :, :3]).as_quat()


def sample_virtual(t, speed=0.0):
    # Left hand lifts and turns while the headset and right hand remain at standing height.
    lift = 0.1 * (1 - math.cos(2 * math.pi * t / 3))
    positions = [[-0.32, 1.15 + lift, -0.25], [0.32, 1.15, -0.25], [0, 1.65, 0]]
    rotations = Rotation.from_euler("x", [lift, 0, 0]).as_quat()
    return np.asarray(positions) + [0, 0, -speed * t], rotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", choices=("virtual", "steamvr"), required=True)
    parser.add_argument(
        "--speed", type=float, default=0.0, help="Simulated headset forward speed in m/s"
    )
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument(
        "--pace", action="store_true", help="Pace virtual samples at wall-clock 50 Hz"
    )
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be positive and finite")
    runtime = None
    if args.input == "steamvr":
        import openvr

        system = openvr.init(openvr.VRApplication_Background)
        runtime = openvr
    try:
        start = time.monotonic()
        for frame in range(round(50 * args.seconds)):
            t = frame * 0.02
            if runtime or args.pace:
                time.sleep(max(0, start + t - time.monotonic()))
            pos, quat = (
                sample_steamvr(runtime, system) if runtime else sample_virtual(t, args.speed)
            )
            print(
                json.dumps(
                    dict(
                        frame=frame,
                        openxr_position=np.asarray(pos).tolist(),
                        openxr_xyzw=np.asarray(quat).tolist(),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
    except BrokenPipeError:
        # A closed consumer usually means the simulated robot fell or the user closed the viewer.
        sys.stdout = open("/dev/null", "w")
    finally:
        if runtime:
            runtime.shutdown()


if __name__ == "__main__":
    main()
