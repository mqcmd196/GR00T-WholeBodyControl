"""Replay 50 Hz full-body pose recordings from the released PICO publisher."""

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np


def pose_frames(path):
    """Yield each measured pose once, verifying overlap in the publisher's sliding windows."""
    files = [path] if path.is_file() else sorted(path.glob("pose_*.npz"))
    if not files:
        raise ValueError(f"No PICO pose recordings found at {path}")
    recent = {}
    indices = deque()
    first = last = None
    for file in files:
        with np.load(file, allow_pickle=False) as recording:
            ids = recording["frame_index"]
            joints = recording["smpl_joints"]
            roots = recording["body_quat_w"]
            if (
                ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu"
                or np.any(np.diff(ids.astype(np.int64)) != 1)
                or joints.shape != (len(ids), 24, 3) or roots.shape != (len(ids), 4)
                or not np.isfinite(joints).all() or not np.isfinite(roots).all()
                or not np.allclose(np.linalg.norm(roots, axis=1), 1, atol=0.002, rtol=0)
            ):
                raise ValueError(f"Invalid full-body frame indices, local joints or root rotations in {file}")
            if last is not None and int(ids[-1]) < last:
                raise ValueError(f"Frame index restarted in {file}. Replay one continuous pose session at a time.")
            while indices and indices[0] < ids[0]:
                del recent[indices.popleft()]
            for index, local, root in zip(ids, joints, roots, strict=True):
                index = int(index)
                if index in recent:
                    previous = recent[index]
                    if not np.array_equal(previous[0], local) or not np.array_equal(previous[1], root):
                        raise ValueError(f"Conflicting copies of PICO frame {index} in {file}")
                    continue
                if last is not None and index != last + 1:
                    raise ValueError(f"Expected PICO frame {last + 1}, received {index} in {file}")
                if first is None:
                    first = index
                indices.append(index)
                recent[index] = (local, root)
                last = index
                yield dict(frame=index-first, local_joints=local.tolist(), root_wxyz=root.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Directory of pose_*.npz windows, or one window")
    args = parser.parse_args()
    for frame in pose_frames(args.recording):
        print(json.dumps(frame, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
