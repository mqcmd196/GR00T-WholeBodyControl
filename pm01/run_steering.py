"""Course commands for a calibrated packed PM01 running stride."""

import numpy as np


def turn_angles(frames, start_s, heading_rad):
    t = np.arange(frames) / 50
    u = np.clip((t - start_s) / 3, 0, 1)
    return heading_rad * u**2 * (3 - 2 * u)


def parse_turn(commands):
    """Accept one forward segment followed by a turn with the body facing the new course."""
    if len(commands) != 2:
        raise ValueError("A native turn needs two commands: forward, then the new running heading")
    first, second = np.asarray(commands, dtype=float)
    if (
        not np.isfinite([first, second]).all()
        or tuple(first[1:]) != (2.2, 0, 0)
        or second[1] != 2.2
        or not np.isclose(second[2], second[3])
        or abs(second[2]) > np.deg2rad(30) + 1e-7
    ):
        raise ValueError("Use 2.2 m/s in both segments, start forward, then match heading and facing within ±30°")
    if (
        first[0] < 0
        or second[0] < 3
        or not np.allclose(np.rint([first[0] * 50, second[0] * 50]), [first[0] * 50, second[0] * 50], rtol=0)
    ):
        raise ValueError("Use 50 Hz durations with at least 3 s in the turning segment")
    return float(first[0]), float(second[2])
