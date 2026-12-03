from itertools import product
from types import SimpleNamespace

import pytest
import torch

from pm01.walk_sampling import install_counts, sampling_weights, training_walks


def test_scores_keep_walk_mass_and_exclude_other_sources():
    clips = [
        dict(key="walk_easy", split="train", source="a.bvh", weight=0.1),
        dict(key="walk_hard", split="train", source="b.bvh", weight=0.3),
        dict(key="walk_other_actor", split="validation", source="c.bvh", weight=0),
        dict(key="walk_synthetic", split="train", source="walk_hard", weight=0.2),
        dict(key="walk_csv", split="train", source="d.csv", weight=0.2),
    ]
    weights = training_walks(dict(clips=clips))
    cases = [dict(clip=k, start=s, damping=d, delay_ms=ms, completed=k == "walk_easy")
             for k, s, d, ms in product(weights, ("reference", "official_stand"), ("sdk", "nominal"), (0, 20, 40))]
    assert sampling_weights(weights, cases) == pytest.approx({"walk_easy": 0.05, "walk_hard": 0.35})
    with pytest.raises(ValueError):
        sampling_weights(weights, cases[:-1])
    with pytest.raises(ValueError):
        sampling_weights(weights, cases + cases[:1])


def test_per_clip_counts_follow_library_order_and_active_ids():
    lib = SimpleNamespace(curr_motion_keys=["walk_b", "other", "walk_a"],
                          sample_motions=lambda n: torch.tensor([0, 0, 2])[:n])
    command = SimpleNamespace(motion_lib=lib, motion_ids=torch.tensor([1, 2, 1]))
    term = SimpleNamespace(process_actions=lambda x: x)
    env = SimpleNamespace(motion_command=command, env=SimpleNamespace(
        action_manager=SimpleNamespace(get_term=lambda name: term)))
    counts = install_counts(env, {"walk_b": 0.1, "walk_a": 0.2})
    assert lib.sample_motions(3).tolist() == [0, 0, 2]
    assert term.process_actions(3) == 3
    command.motion_ids[:] = 0
    term.process_actions(4)
    assert counts.tolist() == [[0, 1, 2], [2, 1, 3]]


def test_floor_start_retime_preserves_later_poses_and_final_standing_duration(monkeypatch, tmp_path):
    import os

    import numpy as np
    from scipy.spatial.transform import Rotation

    monkeypatch.setenv("PM01_WORK", os.environ.get("PM01_WORK", str(tmp_path)))
    from pm01.floor_start_timing import ramp_from_rest

    n = 89
    x = np.arange(n, dtype="f") / 50
    q = np.repeat(x[:, None], 24, axis=1)
    rot = Rotation.from_euler("z", x)
    item = dict(fps=50, dof=q, root_trans_offset=np.c_[x, x * 0, x * 0 + 0.4],
                root_rot=rot.as_quat(scalar_first=True))
    result = ramp_from_rest(item, np.tile([1., 0., 0.], (24, 1)))
    assert len(result["dof"]) == n + 25
    np.testing.assert_array_equal(result["dof"][0], q[0])
    np.testing.assert_array_equal(result["dof"][50:], q[25:])
    np.testing.assert_allclose(result["dof"][1], q[1] / 100)
    np.testing.assert_allclose(result["root_rot"][50:], item["root_rot"][25:], atol=1.e-7)
