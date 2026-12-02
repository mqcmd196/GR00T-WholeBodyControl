import numpy as np
import pytest

from pm01.pico_recording import pose_frames
from pm01.smpl_stream import buffered_packets


def window(folder, sequence, ids, conflicting=False):
    joints = np.zeros((len(ids), 24, 3), np.float32)
    joints[:, 7, 2] = ids
    if conflicting:
        joints[0, 7, 2] += 1
    np.savez(folder / f"pose_{sequence:06d}.npz", frame_index=ids, smpl_joints=joints,
             body_quat_w=np.tile([1, 0, 0, 0], (len(ids), 1)))


def test_ankle_input_survives_overlap_and_buffer_flush(tmp_path):
    window(tmp_path, 0, np.arange(31, 41))
    window(tmp_path, 1, np.arange(32, 42))
    frames = list(buffered_packets(pose_frames(tmp_path)))
    assert len(frames) == 11
    for i, frame in enumerate(frames):
        expected = np.minimum(i + np.arange(10), 10)
        np.testing.assert_array_equal(frame["local_joints"][:, 7, 2], 31 + expected)
        np.testing.assert_array_equal(frame["local_joints"][:, 8, 2], np.zeros(10))
        assert frame["frame"] == i and frame["latest_input_frame"] == expected[-1]


@pytest.mark.parametrize("ids,conflicting", [(np.arange(5, 7), False), (np.arange(2, 4), True)])
def test_missing_and_inconsistent_frames_fail(tmp_path, ids, conflicting):
    window(tmp_path, 0, np.arange(1, 4))
    window(tmp_path, 1, ids, conflicting)
    with pytest.raises(ValueError, match="PICO frame"):
        list(pose_frames(tmp_path))
