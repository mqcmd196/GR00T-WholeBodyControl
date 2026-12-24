from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pm01.sonic_action_imitation import train_rollout
from pm01.stand_entry_replay import StandEntryReplay, training_entries


def command():
    return SimpleNamespace(
        motion_ids=torch.tensor([1, 0, 2], dtype=torch.long),
        motion_start_time_steps=torch.tensor([100, 450, 0], dtype=torch.int32),
        time_steps=torch.zeros(3, dtype=torch.long),
        motion_lib=SimpleNamespace(curr_motion_keys=["other", "walk-b", "walk-a"]),
        use_adaptive_sampling=False,
    )


def fork(replay):
    return dict(update=6400, keys=["walk-a", "walk-b"], stand_entry_replay=replay)


def robot():
    roots = torch.zeros(3, 6)
    roots[1, 0] = 1
    return SimpleNamespace(
        root_physx_view=SimpleNamespace(
            get_root_velocities=lambda: roots,
            get_dof_velocities=lambda: torch.zeros(3, 24),
        )
    )


def test_only_verified_training_sources_may_be_replayed():
    key = "sdk_stand_then_walk1"
    catalog = {"walk1": dict(key="walk1", split="source", subject="1")}
    manifest = dict(
        clips=[
            dict(key=key, source="walk1", split="train", subject="1", start_frame="-1", weight=0.01),
            dict(key="holdout", split="validation", subject="2"),
        ]
    )
    dof = np.zeros((200, 24))
    dof[100:, 0] = np.linspace(0, 1, 100)
    library = {key: dict(fps=50, dof=dof, root_trans_offset=np.zeros((200, 3)), root_rot=np.zeros((200, 4)))}
    assert training_entries(manifest, library, catalog)[key]["frames"] == 200
    catalog["walk1"]["split"] = "validation"
    with pytest.raises(ValueError, match="origin"):
        training_entries(manifest, library, catalog)
    catalog["walk1"]["split"] = "train"
    dof[99, 1] = 0.1
    with pytest.raises(ValueError, match="prefix"):
        training_entries(manifest, library, catalog)
    manifest["clips"][1]["subject"] = "1"
    with pytest.raises(ValueError, match="overlap"):
        training_entries(manifest, library, catalog)


@pytest.mark.parametrize("replay", [False, True])
def test_unchanged_draws_no_extra_rng_and_standing_subset(replay):
    cmd = command()
    recorder = StandEntryReplay(cmd, fork(replay))
    recorder.install()
    times = torch.tensor([300, 0, 73], dtype=torch.int32)
    state = torch.get_rng_state()
    new, stationary = cmd.stationary_start_sampler.sample([12, 18, 7], cmd.motion_ids, times)
    assert times.tolist() == [300, 0, 73] and new.dtype == times.dtype
    assert torch.equal(torch.get_rng_state(), state)
    if replay:
        assert new.tolist() == [0, 0, 0] and stationary.tolist() == [12, 7]
        with pytest.raises(RuntimeError, match="PhysX"):
            recorder.verify_write(robot(), [1])
        recorder.verify_write(robot(), [0, 2])
        assert recorder.verified == [dict(envs=2, root_max=0, joints_max=0)]
    else:
        assert stationary is None and torch.equal(new, times)
    assert recorder.counts[2, :3].tolist() == [1, 1, int(replay)]
    assert recorder.counts[1, :3].tolist() == [1, 0, int(replay)]


def test_exact_phase_boundaries_and_resume():
    cmd = command()
    recorder = StandEntryReplay(cmd, fork(True))
    recorder.verify_write(robot(), [0, 2])
    for update in (6401, 6402):
        for _ in range(6):
            for t in (99, 100, 149, 150):
                cmd.time_steps.fill_(t)
                recorder.observe()
        metrics = recorder.metrics(dict(labeled_states=72, teacher_control_fraction=0))
        n = update - 6400
        assert metrics["entry_transition_frames"] == 12 * n
        state = recorder.snapshot(update, 3)
        assert state["clips"]["walk-a"]["hold_frames"] == 6 * n
        assert state["clips"]["walk-b"]["walk_frames"] == 24 * n
        assert state["other_frames"] == 24 * n
        recorder = StandEntryReplay(cmd, fork(True), state)
    with pytest.raises(ValueError, match="Different"):
        StandEntryReplay(cmd, fork(False), state)
    with pytest.raises(RuntimeError, match="teacher unexpectedly"):
        recorder.metrics(dict(labeled_states=72, teacher_control_fraction=1 / 72))
    with pytest.raises(RuntimeError, match="frame counts"):
        recorder.snapshot(6403, 3)


def test_teacher_provides_labels_on_actual_student_frames_even_at_reset():
    cmd = command()
    recorder = StandEntryReplay(cmd, fork(False))
    obs = dict(actor_obs=torch.zeros(3, 780), tokenizer=torch.zeros(3, 631))

    class Env:
        def step(self, action):
            # The student visits different states after a reset on each tick.
            torch.testing.assert_close(action, torch.zeros_like(action))
            cmd.time_steps.add_(1)
            cmd.motion_ids.copy_(cmd.motion_ids.roll(1))
            return obs, None, torch.ones(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool), {}

    class Policy(torch.nn.Module):
        max_rollout_history = 1

        def __init__(self, value):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.full((24,), value))

        def forward(self, state):
            return self.bias.expand(len(state["actor_obs"]), 1, 24)

    teacher = Policy(1.0).eval().requires_grad_(False)
    student = Policy(0.0)
    env = SimpleNamespace(env=Env(), process_raw_obs=lambda data, flatten: data)
    _, control, step = train_rollout(
        env,
        teacher,
        student,
        torch.optim.AdamW(student.parameters()),
        obs,
        torch.zeros(3, dtype=torch.bool),
        teacher_probability=0,
        observe_action=recorder.observe,
    )
    assert not control.any() and step["teacher_control_fraction"] == 0
    assert step["imitation_loss"] == pytest.approx(0.5)
    assert recorder.metrics(step)["student_control_frames"] == 72
    assert recorder.snapshot(6401, 3)["clips"]["walk-a"]["transition_frames"] == 8
