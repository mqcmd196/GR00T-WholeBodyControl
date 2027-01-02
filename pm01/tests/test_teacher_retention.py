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


def prepare_anchor(trial, tmp_path, arm):
    retention, _, inputs = trial
    initial = tmp_path / "initial.pt"
    anchor = tmp_path / "anchor.pt"
    if arm == "anchor18":
        anchor.write_bytes(initial.read_bytes())
    torch.save(dict(updates=20000, policy={"factor": torch.tensor(3.0)}), initial)
    if arm == "anchor20":
        anchor.write_bytes(initial.read_bytes())
    inputs.update(
        arm=arm,
        retention_weight=0.1,
        parent_updates=20000,
        parent=retention.digest(initial),
        anchor_updates=18000 if arm == "anchor18" else 20000,
        anchor=retention.digest(anchor),
    )


@pytest.mark.parametrize("arm, weight", [(None, 0.0), (None, 0.1), ("control", 0.0), ("retain", 0.1)])
def test_teacher_labels_follow_active_motion_and_shuffled_ppo_batches(trial, arm, weight, monkeypatch, tmp_path):
    retention, trainer, inputs = trial
    inputs["retention_weight"] = weight
    if arm is not None:
        inputs["arm"] = arm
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
    assert receipt["arm"] == ("retain" if weight else "control")
    assert "anchor" not in receipt and "anchor_updates" not in receipt
    for prefix in ("walk_20ms", "other_0ms", "other_40ms"):
        assert receipt[f"{prefix}_frames"] == 2
        assert receipt[f"{prefix}_error_sum"] == 5
        assert receipt[f"{prefix}_weight_sum"] == pytest.approx(2 / 3 if weight else 0)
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


@pytest.mark.parametrize(
    "arm, first, second",
    [
        ("delay", [1 / 12, 1 / 9, 1 / 3], [1 / 8, 1 / 6, 0]),
        ("anchor18", [1 / 12, 1 / 9, 1 / 3], [1 / 8, 1 / 6, 0]),
        ("anchor20", [1 / 12, 1 / 9, 1 / 3], [1 / 8, 1 / 6, 0]),
        ("walk", [1 / 8, 1 / 8, 1 / 8], [1 / 7, 1 / 7, 0]),
        ("walk_delay", [1 / 12, 1 / 9, 1 / 3], [1 / 8, 1 / 6, 0]),
    ],
)
def test_retention_gradient_and_cumulative_strata(trial, tmp_path, monkeypatch, arm, first, second):
    retention, trainer, inputs = trial
    inputs.update(arm=arm, retention_weight=0.1)
    if arm in ("anchor18", "anchor20"):
        prepare_anchor(trial, tmp_path, arm)
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    trainer.create_optimizer()
    groups = torch.tensor([[0, 1, 0, 1, 2], [0, 1, 1, 0, 0]])
    delays = torch.tensor([[0, 0, 1, 2, 2], [0, 0, 1, 1, 2]])
    trainer.frame_groups = groups.unbind(dim=1)
    trainer.frame_delays = delays.unbind(dim=1)
    obs = torch.ones(2, 5, 1)
    factor = 3 if arm == "anchor20" else 2
    padding = torch.zeros_like(groups, dtype=torch.bool)
    padding[1, 4] = True
    rollout = dict(padding_mask=padding, all_obs_dict=dict(actor_obs=obs, tokenizer=-factor * obs))
    monkeypatch.setattr(retention.Trainer, "_get_rollout_data", lambda *args: rollout)
    batch = trainer._get_rollout_data([])
    torch.testing.assert_close(batch["parent_actions"], torch.zeros_like(obs))
    assert not trainer.parent.training and not trainer.parent.factor.requires_grad
    assert trainer.model.policy.factor.item() == 7
    batch["mb_padding_mask"] = padding
    other_metrics = {"ppo": 7}
    monkeypatch.setattr(
        retention.Trainer,
        "_compute_loss",
        lambda self, forward, batch: dict(loss=forward["policy_results"]["action_mean"].sum(), **other_metrics),
    )
    total_loss = 0
    for epoch, factors in enumerate((first, second, [0.0] * 3)):
        if epoch == 1:
            padding[0, 3] = True
        if epoch == 2:
            padding.fill_(True)
        mean = torch.arange(1.0, 11.0).reshape_as(obs).requires_grad_()
        std = torch.ones_like(mean, requires_grad=True)
        forward = dict(policy_results=dict(action_mean=mean, action_std=std))
        result = trainer._compute_loss(forward, batch)
        loss = result.pop("loss")
        assert result == other_metrics
        loss.backward()
        weights = torch.tensor(factors)[delays]
        weights[padding | (groups == 2)] = 0
        if arm in ("walk", "walk_delay"):
            weights[groups == 1] = 0
        torch.testing.assert_close(mean.grad, 1 + 0.2 * mean.detach() * weights.unsqueeze(-1))
        assert std.grad is None
        expected = (mean.detach().square().squeeze(-1) * weights).sum().item()
        assert loss.item() == pytest.approx(55 + 0.1 * expected)
        total_loss += expected

    logs = {}
    trainer.state.global_step = 1
    trainer.append_to_log_dict(logs)
    receipt = retention.read(tmp_path / f"retention-{inputs['parent_updates'] + 1}.json")
    assert receipt["arm"] == arm
    if arm in ("anchor18", "anchor20"):
        assert receipt["update"] == 20001
        assert receipt["parent_updates"] == 20000
        assert receipt["parent"] == inputs["parent"]
        assert receipt["anchor"] == inputs["anchor"]
        assert receipt["anchor_updates"] == inputs["anchor_updates"]
    assert receipt["valid_frames"] == 15 and receipt["batches"] == 3
    assert receipt["frame_loss_sum"] == 504
    assert receipt["loss_sum"] == pytest.approx(total_loss)
    assert logs["retention/action_mse_normalized"] == pytest.approx(504 / 15)
    assert logs["retention/loss"] == pytest.approx(total_loss / 3)
    for group, counts, errors in (("walk", [4, 4, 0], [74, 180, 0]), ("other", [4, 2, 1], [106, 128, 16])):
        for ticks, count in enumerate(counts):
            prefix = f"{group}_{20 * ticks}ms"
            weight = count * (first[ticks] + second[ticks]) / 2 if ticks < 2 else count * first[ticks]
            if group == "other" and arm in ("walk", "walk_delay"):
                weight = 0
            for key, value in (("frames", count), ("error_sum", errors[ticks]), ("weight_sum", weight)):
                name = f"{prefix}_{key}"
                assert receipt[name] == pytest.approx(value)
                assert logs[f"retention/{name}"] == receipt[name]
                assert type(receipt[name]) is (int if key == "frames" else float)


@pytest.mark.parametrize(
    "arm, changes, reason",
    [
        ("anchor18", {"anchor": None}, "SHA"),
        ("anchor20", {"anchor": "changed"}, "SHA"),
        ("anchor18", {"anchor_updates": 20000}, "18000-update retention anchor"),
        ("anchor20", {"anchor_updates": 18000}, "20000-update retention anchor"),
        ("anchor18", {"parent_updates": 18000}, "20000-update teacher restart"),
        ("anchor20", {"retention_weight": 0.0}, "retention weight"),
    ],
)
def test_rejects_inconsistent_anchor_plan(trial, tmp_path, arm, changes, reason):
    retention, trainer, inputs = trial
    prepare_anchor(trial, tmp_path, arm)
    inputs.update(changes)
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    with pytest.raises(ValueError, match=reason):
        trainer.create_optimizer()


@pytest.mark.parametrize("arm", ["anchor18", "anchor20"])
def test_rejects_wrong_anchor_even_with_matching_declared_sha(trial, tmp_path, arm):
    retention, trainer, inputs = trial
    prepare_anchor(trial, tmp_path, arm)
    anchor = tmp_path / "anchor.pt"
    if arm == "anchor18":
        anchor.write_bytes((tmp_path / "initial.pt").read_bytes())
    else:
        torch.save(dict(updates=20000, policy={"factor": torch.tensor(5.0)}), anchor)
    inputs["anchor"] = retention.digest(anchor)
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    with pytest.raises(ValueError, match="restart relationship"):
        trainer.create_optimizer()


def test_anchor_requires_separate_checkpoint_at_declared_update(trial, tmp_path):
    retention, trainer, inputs = trial
    prepare_anchor(trial, tmp_path, "anchor18")
    anchor = tmp_path / "anchor.pt"
    torch.save(dict(updates=19000, policy={"factor": torch.tensor(2.0)}), anchor)
    inputs["anchor"] = retention.digest(anchor)
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    with pytest.raises(ValueError, match="18000-update retention anchor"):
        trainer.create_optimizer()
    anchor.unlink()
    with pytest.raises(ValueError, match="anchor.pt"):
        trainer.create_optimizer()


@pytest.mark.parametrize("arm, weight", [("wrong", 0.1), ("walk", 0.0), ("delay", 0.2), ("control", 0.1)])
def test_rejects_unknown_or_inconsistent_arm(trial, tmp_path, arm, weight):
    retention, trainer, inputs = trial
    inputs.update(arm=arm, retention_weight=weight)
    retention.write(tmp_path / "continuation.json", dict(inputs=inputs))
    with pytest.raises(ValueError, match="retention weight"):
        trainer.create_optimizer()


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
