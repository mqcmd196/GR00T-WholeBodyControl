import numpy as np
from scipy.spatial.transform import Rotation

from pm01.run_course import orient_course


def test_course_rotates_reference_and_velocity_without_a_step_at_standing_start():
    n = 160
    x = np.arange(n) * 0.04
    p = np.column_stack((x, np.zeros(n), np.full(n, 0.8))).astype("f")
    q = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype("f")
    item = dict(
        root_rot=q, root_trans_offset=p, dof=np.zeros((n, 24)), pose_aa=np.zeros((n, 25, 3))
    )
    angle = 0.27
    transformed = orient_course(item, angle)
    np.testing.assert_array_equal(transformed["root_trans_offset"][0], p[0])
    np.testing.assert_array_equal(transformed["root_rot"][0], q[0])
    np.testing.assert_allclose(transformed["root_trans_offset"][:, 2], p[:, 2])
    delta = np.diff(transformed["root_trans_offset"], axis=0)
    np.testing.assert_allclose(np.linalg.norm(delta, axis=1), 0.04, atol=1e-6)
    np.testing.assert_allclose(np.arctan2(delta[100:, 1], delta[100:, 0]), angle, atol=4e-6)
    np.testing.assert_allclose(
        Rotation.from_quat(transformed["root_rot"], scalar_first=True).as_rotvec(),
        transformed["pose_aa"][:, 0],
        atol=1e-6,
    )
    np.testing.assert_array_equal(item["root_trans_offset"][:, 1], 0)


def test_course_recipe_publishes_only_after_all_four_physical_starts(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace
    from pathlib import Path
    from pm01.paths import digest, read, write
    from pm01.run_course import prepare_course

    packed, policy, output = [tmp_path / n for n in ("run.npz", "student.pt", "course.json")]
    packed.write_bytes(b"reference")
    policy.write_bytes(b"controller")
    calls = []

    def simulate(cmd, check):
        calls.append(cmd)
        rows = [
            dict(
                completed=True,
                sustained_2mps=True,
                command_displacement_xy_m=[60.0, -10.0],
                post_acceleration_median_mps=2.1,
                post_acceleration_p10_mps=1.9,
                final_two_seconds_mean_mps=2.1,
                max_lateral_deviation_m=1.0,
            )
            for _ in range(6)
        ]
        write(
            Path(cmd[cmd.index("--output") + 1]),
            dict(
                cases=rows,
                track_course=False,
                repeated_stride={"start": 3},
                start="official_stand",
                commands=[[30.0, 2.2, 0.0, 0.0]],
                policy_sha256=digest(policy),
                packed_reference_sha256=digest(packed),
            ),
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", simulate)
    prepare_course(tmp_path, policy, packed, output)
    assert len(calls) == 5 and read(output)["controller"] == digest(policy)
    prepare_course(tmp_path, policy, packed, output)
    assert len(calls) == 5


def test_segmented_turn_respects_command_time_and_matches_facing():
    import pytest
    from pm01.run_steering import parse_turn, turn_angles

    for sign in (-1, 1):
        angle = sign * np.pi / 6
        command = [[5, 2.2, 0, 0], [7, 2.2, angle, angle]]
        start, target = parse_turn(command)
        yaw = turn_angles(600, start, target)
        np.testing.assert_array_equal(yaw[:251], 0.0)
        np.testing.assert_allclose(yaw[325], angle / 2)
        np.testing.assert_allclose(yaw[400:], angle)
        with pytest.raises(ValueError):
            parse_turn([command[0], [7, 2.2, angle, 0]])
        with pytest.raises(ValueError):
            parse_turn([command[0], [2, 2.2, angle, angle]])
