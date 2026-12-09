from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import torch


def test_extended_replay_preserves_first_tracking_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.evaluate import simulate

    limit = dict(params=dict(threshold_adaptive=True, root_height_threshold=.45, threshold=1., down_threshold=2.))
    cfg = OmegaConf.create(dict(manager_env=dict(terminations=dict(anchor_pos=limit, ee_body_pos=limit))))
    scores = [0., 1.5, 3., 0.]
    sdk = SimpleNamespace(base=0, q=np.arange(24), m=SimpleNamespace(geom=lambda name: SimpleNamespace(id=0)),
                          observations=lambda *args: {}, errors=lambda data, ref, t: {"anchor_pos": scores[t]},
                          init=lambda ref: SimpleNamespace(qpos=np.zeros(24), qvel=np.zeros(24),
                                                           xpos=np.zeros((1, 3)), contact=[]))
    source = dict(root_pos_w=np.ones((4, 3)))
    args = (sdk, cfg, lambda obs: torch.zeros(24), source, 0)
    strict = simulate(*args, advance_step=lambda *args: None)
    observed = simulate(*args, advance_step=lambda *args: None, observe_after_failure=True)
    assert not strict["completed"] and not observed["completed"]
    assert strict["first_failure"] == observed["first_failure"]
    assert observed["first_failure"]["errors"] == {"anchor_pos": 1.5}
    assert strict["survival_s"] == observed["survival_s"] == .04
    assert len(strict["velocity_xy_m_s"]) == 2
    assert len(observed["velocity_xy_m_s"]) == observed["simulated_ticks"] == 4
