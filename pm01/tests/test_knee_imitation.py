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


def test_distillation_packs_named_isaac_terms_at_reset_and_after_each_step(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.models import pack_reference_tokenizer
    from pm01.sonic_action_imitation import train_rollout

    inputs = torch.arange(631, dtype=torch.float32).repeat(2, 1)

    def observation(tick):
        token = inputs + tick
        extra = torch.full((2, 240), float("nan"))
        return {
            "actor_obs": torch.zeros(2, 780),
            "tokenizer": {
                "command_multi_future_lower_body": extra,
                "command_multi_future_root_transforms_nonflat": token[:, 541:].reshape(2, 10, 9),
                "command_z": extra[:, :1],
                "motion_anchor_ori_b_mf_nonflat": token[:, 481:541].reshape(2, 10, 6),
                "command_multi_future_nonflat": token[:, 1:481].reshape(2, 10, 48),
                "encoder_index": token[:, :1],
            },
        }

    class Env:
        def __init__(self):
            self.env = self
            self.tick = 0

        def step(self, action):
            assert action.shape == (2, 24)
            self.tick += 1
            done = torch.zeros(2, dtype=torch.bool)
            return observation(self.tick), None, done, done, {}

        def process_raw_obs(self, obs, flatten_dict_obs):
            assert not flatten_dict_obs
            return obs

    class Policy(nn.Module):
        max_rollout_history = 1

        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(24))

        def forward(self, state):
            token = state["tokenizer"].squeeze(1)
            # The timestep rides in the first scalar of each example.
            torch.testing.assert_close(token - token[:, :1], inputs[0].expand_as(token))
            return self.bias.expand(len(token), 1, 24)

    teacher = Policy().eval().requires_grad_(False)
    student = Policy()
    obs, _, metrics = train_rollout(
        Env(),
        teacher,
        student,
        torch.optim.Adam(student.parameters()),
        observation(0),
        torch.ones(2, dtype=torch.bool),
        teacher_probability=0.5,
        steps=3,
        pack_tokenizer=pack_reference_tokenizer,
    )
    torch.testing.assert_close(pack_reference_tokenizer(obs["tokenizer"]), inputs + 3)
    assert metrics["labeled_states"] == 6
