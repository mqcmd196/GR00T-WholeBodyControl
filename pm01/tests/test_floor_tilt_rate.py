from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from pm01 import floor_tilt_rate as tilt


def test_tilt_rate_matches_heading_invariant_finite_difference():
    rotations = Rotation.from_euler("xyz", [[0.5, 1.1, -0.4], [1.5, -0.8, 1.3]])
    omega = np.array([[1.1, -2.3, 0.5], [2, 0.2, -1.3]])
    down = np.array([0.0, 0.0, -1.0])

    def rate(r, w):
        return tilt.tilt_rate(torch.from_numpy(r.as_quat(scalar_first=True)), torch.from_numpy(w))

    h = 1.0e-7
    new = Rotation.from_rotvec(omega * h) * rotations
    np.testing.assert_allclose(
        rate(rotations, omega), (new.inv().apply(down) - rotations.inv().apply(down)) / h, atol=5e-7
    )
    yaw = Rotation.from_euler("z", 1.27)
    torch.testing.assert_close(rate(rotations, omega), rate(yaw * rotations, yaw.apply(omega)))
    target = torch.tensor([[1.0, 0, 0]]).repeat(5, 1)
    actual = torch.tensor([[1.0, 0, 0], [0, 0, 0], [-1, 0, 0], [2, 0, 0], [0, 1, 0]])
    torch.testing.assert_close(tilt.tilt_credit(actual, target), torch.tensor([1.0, 0, 0, 0, 0]))


def test_measured_reward_stays_inside_selected_clip_and_low_frames(tmp_path, monkeypatch):
    from pm01.paths import write

    write(tmp_path / "lying-training-panel.json", {"motions": [{"key": "floor", "split": "train"}]})
    monkeypatch.setattr(tilt, "WORK", tmp_path)

    class Library:
        curr_motion_keys = ["ordinary", "floor"]
        length_starts = torch.tensor([0, 8])
        body_quat_w = torch.tensor(
            Rotation.from_euler("x", np.arange(16) * 0.02).as_quat(scalar_first=True)
        ).float()[:, None]

        def get_root_quat_w(self, m, t):
            return self.body_quat_w[self.length_starts[m] + t, 0]

        def get_root_pos_w(self, m, t):
            z = (t == 1).float() * 0.5 + 0.2
            return torch.stack((0 * z, 0 * z, z), dim=1)

    lib = Library()
    m = torch.tensor([0, 1, 1, 1])
    t = torch.tensor([0, 0, 1, 7])
    q = lib.get_root_quat_w(m, t)
    omega = torch.tensor([1.0, 0, 0]).repeat(4, 1)
    view = SimpleNamespace(
        get_link_transforms=lambda: torch.cat((omega * 0, q[:, [1, 2, 3, 0]]), 1)[:, None],
        get_link_velocities=lambda: torch.cat((omega * 0, omega), 1)[:, None],
    )
    robot = SimpleNamespace(
        body_names=["LINK_BASE"],
        root_physx_view=view,
        data=SimpleNamespace(body_quat_w=q[:, None], body_ang_vel_w=omega[:, None]),
    )
    c = SimpleNamespace(
        motion_ids=m,
        time_steps=t,
        motion_start_time_steps=t * 0,
        robot=robot,
        motion_lib=lib,
        robot_anchor_body_index=0,
        motion_anchor_body_index=0,
    )
    tracker = tilt.FloorTiltRate(c)
    value = tracker.measure(c)
    assert 0.9 < value[1] <= 1 and value[[0, 2, 3]].count_nonzero() == 0
    assert (
        tracker.receipt()["counts"] == [[1, 0, 1]]
        and tracker.receipt()["readbacks"][0]["max_rate_error_s"] < 1e-5
    )


def test_reference_diagnosis_requires_both_delays_in_both_teachers():
    from copy import deepcopy

    from pm01.prepare_floor_tilt_teacher import paired_slow_starts

    case = dict(
        key="turn",
        source="take",
        subject="p",
        orientation_failure=True,
        active=10,
        slow=5,
        physical_readback_max=0.0,
    )
    a = dict(
        split="train",
        teacher="a",
        panel="panel",
        cases={f"turn/{ms}": dict(case, delay_ms=ms) for ms in (0, 40)},
    )
    b = deepcopy(a)
    b["teacher"] = "b"
    assert set(paired_slow_starts(a, b)) == {"turn"}
    b["cases"]["turn/40"]["slow"] = 4
    assert not paired_slow_starts(a, b)


def test_tilt_rate_is_an_optional_reward_term():
    import ast
    from pathlib import Path

    schema = Path(__file__).resolve().parents[2] / "gear_sonic/envs/manager_env/mdp/rewards.py"
    cls = next(
        c
        for c in ast.parse(schema.read_text()).body
        if isinstance(c, ast.ClassDef) and c.name == "RewardsCfg"
    )
    defaults = {
        target.id: field.value
        for field in cls.body
        if isinstance(field, ast.Assign)
        for target in field.targets
        if isinstance(target, ast.Name)
    }
    assert ast.literal_eval(defaults["floor_tilt_rate"]) is None
