from types import SimpleNamespace

import pytest
import torch


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, obs):
        return self.factor * obs["actor_obs"] + obs["tokenizer"]


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    monkeypatch.setenv("PM01_STAGE_DIR", str(tmp_path))
    monkeypatch.setenv("PM01_STAGE", "teacher")
    from pm01 import teacher_retention as retention

    monkeypatch.setattr(retention, "DATA", tmp_path)
    monkeypatch.setattr(retention.Trainer, "create_optimizer", lambda self: None)
    policy = Policy()
    initial = tmp_path / "initial.pt"
    torch.save(dict(updates=18000, policy=policy.state_dict()), initial)
    (tmp_path / "last.pt").hardlink_to(initial)
    policy.factor.data.fill_(7)
    trainer = object.__new__(retention.RetentionTrainer)
    trainer.model = SimpleNamespace(policy=policy)
    trainer.optimizer = None
    trainer.state = SimpleNamespace(global_step=0)
    inputs = dict(parent_updates=18000, parent=retention.digest(initial))
    return retention, trainer, inputs


@pytest.mark.parametrize("weight", [0.0, 0.1])
def test_teacher_labels_follow_active_motion_and_shuffled_ppo_batches(trial, weight, monkeypatch, tmp_path):
    retention, trainer, inputs = trial
    inputs["retention_weight"] = weight
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    clips = [
        dict(key="walk1", source="walk.bvh", split="train"),
        dict(key="walk_csv", source="walk.csv", split="train"),
        dict(key="dance", source="dance.bvh", split="train"),
        dict(key="sdk_stand_then_walk1", source="walk1", split="train"),
        dict(key="walk2", source="walk2.bvh", split="validation"),
    ]
    retention.write(tmp_path / "manifest.json", dict(clips=clips))
    names = ["walk_csv", "dance", "walk1", "sdk_stand_then_walk1"]
    with pytest.raises(ValueError, match="training motion"):
        retention.motion_groups(dict(clips=clips), names[:-1] + ["walk2"], "cpu")
    command = SimpleNamespace(
        motion_lib=SimpleNamespace(curr_motion_keys=names), motion_ids=torch.tensor([0, 1, 2])
    )
    trainer.env = SimpleNamespace(motion_command=command)
    stage = retention.StageCallback()
    stage.offset = 18000
    stage.delay = SimpleNamespace(ticks=torch.tensor([[0], [2], [1]]))
    trainer.callback_handler = SimpleNamespace(callbacks=[stage])

    def rollout(self, model, obs):
        self.policy_step(model, obs)
        command.motion_ids[:] = torch.tensor([3, 2, 0])
        stage.delay.ticks.zero_()
        self.policy_step(model, obs)

    monkeypatch.setattr(retention.Trainer, "_rollout_step", rollout)
    monkeypatch.setattr(retention.Trainer, "policy_step", lambda *args: None)
    obs = torch.arange(12.0).reshape(2, 3, 2)
    trainer.storage = SimpleNamespace(
        query_key=lambda key: obs if key == "actor_obs" else torch.ones_like(obs),
        actions=obs,
        action_mean=obs,
        action_sigma=obs,
        actions_log_prob=obs[..., :1],
        values=obs,
        rewards=obs,
        returns=obs,
        advantages=obs,
        dones=torch.zeros(2, 3, 1, dtype=torch.bool),
    )
    trainer.accelerator = SimpleNamespace(device="cpu")
    trainer.use_symmetry = trainer.use_padding_mask = False
    rng = torch.random.get_rng_state()
    trainer.create_optimizer()
    trainer._rollout_step(trainer.model, {})
    data = trainer._get_rollout_data(["tokenizer", "actor_obs"])
    data["padding_mask"][1, 1] = True
    batch = trainer._get_mb_rollout_data(data, torch.tensor([2, 0, 1]))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not trainer.parent.training and not trainer.parent.factor.requires_grad
    assert trainer.model.policy.factor.item() == 7
    assert batch["lafan"].tolist() == [[True, False], [False, True], [True, True]]
    target = batch["parent_actions"]
    torch.testing.assert_close(target, 2 * batch["mb_obs_dict"]["actor_obs"] + 1)
    assert not target.requires_grad

    mean = (target + torch.tensor([2.0, 4.0])).requires_grad_()
    std = torch.full_like(mean, 2.0, requires_grad=True)
    forward = dict(policy_results=dict(action_mean=mean, action_std=std))
    ppo = mean.sum()
    monkeypatch.setattr(retention.Trainer, "_compute_loss", lambda *args: dict(loss=ppo))
    result = trainer._compute_loss(forward, batch)["loss"]
    result.backward()
    assert std.grad is None
    expected = torch.ones_like(mean)
    expected[[0, 1, 2], [0, 1, 0]] += weight * torch.tensor([1 / 6, 1 / 3])
    torch.testing.assert_close(mean.grad, expected)
    if weight == 0:
        assert result is ppo
    trainer._compute_loss(forward, batch)
    logs = {}
    trainer.state.global_step = 1
    trainer.append_to_log_dict(logs)
    assert logs["retention/loss"] == logs["retention/action_mse_normalized"] == 2.5
    receipt = retention.read(tmp_path / "retention-18001.json")
    assert [receipt[f"{key}_frames"] for key in ("walk", "other", "bones")] == [2, 2, 2]
    assert [receipt[f"frames_{ms}ms"] for ms in (0, 20, 40)] == [4, 1, 1]
    assert (receipt["valid_frames"], receipt["batches"], receipt["loss_sum"], receipt["frame_loss_sum"]) == (
        6,
        2,
        5,
        15,
    )
    for step in (2, 2000, 4000, 6000):
        trainer.state.global_step = step
        trainer._get_rollout_data(["tokenizer", "actor_obs"])
        empty = dict(batch, lafan=torch.zeros_like(batch["lafan"]))
        assert trainer._compute_loss(forward, empty)["loss"] == ppo
        trainer.append_to_log_dict(logs)
        assert logs["retention/loss"] == 0
        path = tmp_path / f"retention-{18000 + step}.json"
        assert path.exists() == (step != 2)
    receipt = retention.read(path)
    assert (receipt["walk_frames"], receipt["valid_frames"], receipt["batches"], receipt["loss_sum"]) == (
        10,
        6,
        6,
        5,
    )


def test_rejects_resume_and_mismatched_teacher(trial, tmp_path):
    retention, trainer, inputs = trial
    inputs.update(retention_weight=0.1, parent_updates=16000)
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    with pytest.raises(ValueError, match="18000"):
        trainer.create_optimizer()
    inputs["parent_updates"] = 18000
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    (tmp_path / "last.pt").unlink()
    torch.save(dict(updates=18100), tmp_path / "last.pt")
    with pytest.raises(ValueError, match="fresh"):
        trainer.create_optimizer()
