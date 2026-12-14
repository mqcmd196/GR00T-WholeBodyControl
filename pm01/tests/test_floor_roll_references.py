import numpy as np
from scipy.spatial.transform import Rotation


def test_low_rotation_excludes_yaw_and_separated_low_intervals(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_roll_references import low_rotation

    angles = [0, 15, 60, 85, 85]
    pos = np.zeros((5, 3))
    pos[:, 2] = [0.2, 0.2, 0.6, 0.2, 0.2]

    def motion(axis):
        rotation = Rotation.from_euler(axis, angles, degrees=True)
        return dict(fps=50, root_rot=rotation.as_quat(scalar_first=True), root_trans_offset=pos)

    np.testing.assert_allclose(low_rotation(motion("x")), 15, atol=1e-5)
    np.testing.assert_allclose(low_rotation(motion("z")), 0, atol=1e-5)
    pos[:, 2] = 0.2
    np.testing.assert_allclose(low_rotation(motion("x")), 85, atol=1e-5)


def test_original_training_rolls_only(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.lying_recovery_references import ROLL_PROFILE, select

    take = dict(
        actor="A1",
        split="train",
        take="side_roll_R_001",
        key="side",
        source="side.csv",
        mirrored=False,
        locally_available=True,
    )
    safety = {**take, "key": "safety", "take": "safety_roll_315_L_002"}
    other = [
        {**take, "key": "val", "actor": "A2", "split": "validation"},
        {**take, "key": "held", "actor": "A3", "split": "test"},
        {**take, "key": "mirror", "mirrored": True},
        {**take, "key": "missing", "locally_available": False},
        {**take, "key": "dance", "take": "dance_roll_001"},
    ]
    assert select([take, safety, *other], ROLL_PROFILE) == [take, safety]
