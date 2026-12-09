from types import SimpleNamespace

import torch
from torch import nn


def test_knee_labels_follow_motion_reassignments_and_count_every_frame(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.knee_distillation import KneeLabels

    ids = torch.tensor([0, 0, 1, 2])
    cmd = SimpleNamespace(motion_ids=ids, motion_lib=SimpleNamespace(curr_motion_keys=["walk", "knee", "sit"]))
    expert = nn.Linear(2, 24)
    parent = nn.Linear(2, 24)
    model = KneeLabels(cmd, {"knee"}, expert, parent)
    obs = torch.ones(4, 1, 2)
    for order in [[0, 0, 1, 2], [1, 1, 2, 0]]:
        cmd.motion_ids = torch.tensor(order)
        output = model(obs)
        for i, key in enumerate(order):
            torch.testing.assert_close(output[i], (expert if key == 1 else parent)(obs[i]))
    assert model.frames.tolist() == [3, 3, 2]
