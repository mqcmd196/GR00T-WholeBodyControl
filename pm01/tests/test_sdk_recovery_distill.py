import torch


def test_output_fit_gives_each_motion_the_same_weight(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.sdk_recovery_distill import fit_output

    head = torch.nn.Linear(2, 3)
    x = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    y = torch.tensor([[1., 2., 3.], [-1., -2., -3.], [2., 1., 0.], [-2., -1., 0.]])
    samples = {"rise": [(x, y)], "other": [(x, y * 0.5)]}
    measured = fit_output(samples, head)
    samples["rise"].append((x, y))
    torch.testing.assert_close(fit_output(samples, head), measured)
    prediction = x @ measured[:-1] + measured[-1]
    assert (prediction - y).square().mean() < y.square().mean() / 4


def test_specialist_panel_checks_split_and_actual_training_arrays(monkeypatch, tmp_path):
    import joblib
    import numpy as np
    import pytest

    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.knee_distillation import floor_label_keys
    from pm01.paths import digest

    sample = {key: np.arange(4) for key in ("dof", "pose_aa", "root_rot", "root_trans_offset")}
    sample["fps"] = 50
    file = tmp_path / "motion.pkl"
    joblib.dump(sample, file)
    row = dict(key="rise", path=str(file), sha256=digest(file), split="train", family="floor")
    assert floor_label_keys([row], {"rise": sample}) == {"rise"}
    with pytest.raises(ValueError, match="Unmatched"):
        floor_label_keys([{**row, "split": "validation"}], {"rise": sample})
    with pytest.raises(ValueError, match="differs"):
        floor_label_keys([row], {"rise": {**sample, "dof": sample["dof"] + 1}})
