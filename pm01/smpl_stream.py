"""Generate the SONIC pose horizon from a causal 50 Hz SMPL-24 stream."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation


def preview(poses, previous, method):
    """Return N x 10 x 72. The first predicted sample is the measured pose."""
    now = np.asarray(poses, dtype=np.float32).reshape(-1, 24, 3)
    if len(now) == 0 or not np.isfinite(now).all():
        raise ValueError("Expected finite SMPL poses")
    if method == "hold":
        return np.repeat(now.reshape(-1, 1, 72), 10, axis=1)
    if method != "predict":
        raise ValueError("Expected hold or predict")
    last = np.asarray(previous, dtype=np.float32).reshape(now.shape)
    r = Rotation.from_rotvec(now.reshape(-1, 3))
    before = Rotation.from_rotvec(last.reshape(-1, 3))
    delta = (before.inv() * r).as_rotvec().reshape(-1, 24, 3)
    norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    # Cap joint angular speed at 10 rad/s and decay it over four control ticks.
    delta *= np.minimum(1, 0.2 / np.maximum(norm, 1e-12))
    steps = 4 * (1 - np.exp(-np.arange(10) / 4))
    advance = (delta[:, None] * steps[None, :, None, None]).reshape(-1, 3)
    measured = np.broadcast_to(r.as_quat().reshape(-1, 1, 24, 4), (len(now), 10, 24, 4))
    pred = Rotation.from_quat(measured.reshape(-1, 4)) * Rotation.from_rotvec(advance)
    return pred.as_rotvec().reshape(-1, 10, 72).astype("f")


def _forecast_tail(frames, observed, key):
    """Use only the last two measured frames, cap the speed and decay over three ticks."""
    if observed < 2 or observed == len(frames):
        return frames
    last, before = frames[observed - 1], frames[observed - 2]
    steps = 3 * (1 - np.exp(-np.arange(1, len(frames) - observed + 1) / 3))
    if key == "local_joints":
        delta = last - before
        delta *= np.minimum(1, 0.06 / np.maximum(1e-9, np.linalg.norm(delta, axis=-1, keepdims=True)))
        frames[observed:] = last + steps[:, None, None] * delta
    elif key in ("pose_aa", "root_wxyz"):
        if key == "pose_aa":
            previous = Rotation.from_rotvec(before.reshape(-1, 3))
            now = Rotation.from_rotvec(last.reshape(-1, 3))
        else:
            previous = Rotation.from_quat(before[None], scalar_first=True)
            now = Rotation.from_quat(last[None], scalar_first=True)
        delta = (previous.inv() * now).as_rotvec()
        delta *= np.minimum(1, 0.2 / np.maximum(1e-9, np.linalg.norm(delta, axis=-1, keepdims=True)))
        for i, t in enumerate(steps, observed):
            predicted = now * Rotation.from_rotvec(t * delta)
            frames[i] = (
                predicted.as_rotvec().flatten() if key == "pose_aa" else predicted.as_quat(scalar_first=True)[0]
            )
    return frames


def buffered_packets(packets, lookahead=9, *, forecast=False, pose_forecast=None):
    """Emit a ten-sample horizon after 0–9 future packets. Forecast the padded tail when requested."""
    if not isinstance(lookahead, int) or not 0 <= lookahead <= 9:
        raise ValueError("SMPL lookahead must be a whole number of frames from 0 to 9")
    if pose_forecast is not None and lookahead != 3:
        raise ValueError("The PICO predictor uses three future input frames")
    past = deque(maxlen=getattr(pose_forecast, "history_frames", 11))
    window = deque()

    def oldest(extrapolate=False):
        count = len(window)
        samples = list(window)
        samples += [samples[-1]] * (10 - len(samples))
        first = dict(window.popleft())
        for key in channels:
            first[key] = np.stack([p[key] for p in samples])
            if extrapolate and pose_forecast is not None and key == "local_joints":
                first[key][count:] = pose_forecast.predict(past)
            elif extrapolate:
                _forecast_tail(first[key], count, key)
        if "wrist" in first:
            first["wrist"] = np.stack([p["wrist"] for p in samples])
        first["latest_input_frame"] = samples[-1]["frame"]
        return first

    has_wrist = None
    channels = None
    for index, packet in enumerate(packets):
        if packet["frame"] != index:
            raise ValueError("Missing or out-of-order 50 Hz SMPL input frame")
        keys = ("pose_aa",) if "pose_aa" in packet else ("local_joints", "root_wxyz")
        if channels is not None and keys != channels:
            raise ValueError("SMPL input format changed during playback")
        channels = keys
        sample = dict(packet)
        if pose_forecast is not None and keys == ("pose_aa",):
            raise ValueError("The PICO predictor requires local_joints and root_wxyz")
        if keys == ("pose_aa",):
            pose = np.asarray(packet["pose_aa"], dtype=np.float32)
            if pose.shape not in ((72,), (24, 3)) or not np.isfinite(pose).all():
                raise ValueError("Buffered SMPL input requires one finite 72-value pose per frame")
            sample["pose_aa"] = pose.reshape(72)
        else:
            local = np.asarray(packet.get("local_joints"), dtype=np.float32)
            root = np.asarray(packet.get("root_wxyz"), dtype=np.float32)
            if (
                local.shape != (24, 3)
                or not np.isfinite(local).all()
                or root.shape != (4,)
                or not np.isclose(np.linalg.norm(root), 1, atol=0.002, rtol=0)
            ):
                raise ValueError("Expected 24 finite pelvis-local joints and one unit wxyz root rotation")
            sample.update(local_joints=local, root_wxyz=root)
        if has_wrist is None:
            has_wrist = "wrist" in packet
        if ("wrist" in packet) != has_wrist:
            raise ValueError("Wrist data must be present throughout the buffered stream or omitted")
        if has_wrist:
            wrist = np.asarray(sample["wrist"], dtype=np.float32)
            if wrist.shape != (6,) or not np.isfinite(wrist).all():
                raise ValueError("Expected six finite wrist values per buffered input frame")
            sample["wrist"] = wrist
        if pose_forecast is not None:
            past.append(sample["local_joints"])
        window.append(sample)
        if len(window) == lookahead + 1:
            yield oldest(forecast or pose_forecast is not None)
    while window:
        yield oldest()


def recording(poses, method):
    from pm01.modalities import smpl_axis_angle

    poses = np.asarray(poses).reshape(-1, 72)
    if method == "buffered":
        # FK is frame-local. Apply it once per input and use the same endpoint padding as live.
        joints, roots = smpl_axis_angle(poses)
        indices = np.minimum(np.arange(len(poses))[:, None] + np.arange(10), len(poses) - 1)
        return dict(local_joints=joints[indices], root_wxyz=roots[indices])
    prev = np.concatenate([poses[:1], poses[:-1]])
    xyz, quat = [], []
    for start in range(0, len(poses), 32):
        f = preview(poses[start : start + 32], prev[start : start + 32], method)
        j, r = smpl_axis_angle(f.reshape(-1, 72))
        xyz.append(j.reshape(-1, 10, 24, 3))
        quat.append(r.reshape(-1, 10, 4))
    return dict(local_joints=np.concatenate(xyz), root_wxyz=np.concatenate(quat))
