from types import SimpleNamespace

import numpy as np
import pytest
import torch


def test_contact_inventory_excludes_held_sources_and_conflicting_clip_keys(tmp_path, monkeypatch):
    import joblib
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_contact_inventory import training_motions
    from pm01.paths import write

    args = SimpleNamespace(library=tmp_path / "train.pkl", manifest=tmp_path / "manifest.json",
                           floor_library=tmp_path / "supplement.pkl", floor_manifest=tmp_path / "floor.json")
    train = dict(key="rise", split="train", source="first.bvh", subject="one", sha256="1")
    validation = dict(key="held", split="validation", source="second.bvh", subject="two", sha256="2")
    write(args.manifest, dict(clips=[train, validation]))
    joblib.dump({"rise": {}}, args.library)
    joblib.dump({"rise": {}, "late_rise": {}}, args.floor_library)
    extra = dict(key="late_rise", group="recording", split="train", source="first.bvh")
    write(args.floor_manifest, dict(clips=[extra]))
    assert [(r["key"], r["subject"]) for r, _ in training_motions(args)] == [("rise", "one"), ("late_rise", "one")]
    write(args.floor_manifest, dict(clips=[{**extra, "source": "second.bvh"}]))
    with pytest.raises(ValueError, match="held-out"):
        list(training_motions(args))
    write(args.floor_manifest, dict(clips=[{**extra, "key": "rise", "source": "third.bvh"}]))
    with pytest.raises(ValueError, match="Conflicting source"):
        list(training_motions(args))


def test_knee_policy_uses_first_measured_support_and_resets_each_rollout(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01 import floor_policy_reflection as module

    transform = SimpleNamespace(observations=lambda x: -x, matrix=torch.eye(2))
    monkeypatch.setattr(module, "PolicyReflection", lambda _: transform)
    sdk = SimpleNamespace(
        m=SimpleNamespace(body=lambda _: SimpleNamespace(id=7)),
        nonfoot_load=lambda loads: loads,
        weight_n=100.0,
        initial_height=0.32,
    )
    policy = module.KneeStartPolicy(lambda x: x, sdk)
    obs = torch.tensor([[2.0, 3.0]])
    steps = [
        (0, {7: 6}, obs),
        (1, {7: 15}, -obs),
        (2, {3: 50}, -obs),
        (0, {3: 12}, obs),
        (1, {7: 20}, obs),
        (0, {}, obs),
        (7, {7: 39}, obs),
    ]
    for tick, loads, expected in steps:
        assert torch.equal(policy.at(obs, None, tick, loads, sdk), expected)
    sdk.initial_height = 0.8
    assert torch.equal(policy.at(obs, None, 0, {7: 42}, sdk), obs)


@pytest.mark.parametrize("time_dtype", [torch.int32, torch.int64])
def test_stationary_phases_and_physics_readback(time_dtype):
    from pm01.stationary_floor_sampling import StationaryFloorStarts

    s = StationaryFloorStarts(["walk", "floor"], [55, 80], {"floor": [0, 22]}, 1, "cpu")
    motions = torch.tensor([0, 1, 0, 1, 1])
    times = torch.tensor([6, 7, 8, 9, 10], dtype=time_dtype)
    sampled, resting = s.sample([10, 11, 12, 13, 14], motions, times)
    assert sampled.dtype == times.dtype
    assert torch.equal(resting, torch.tensor([11, 13, 14]))
    assert sampled[[0, 2]].tolist() == [6, 8]
    assert set(sampled[[1, 3, 4]].tolist()) <= {0, 22}
    assert not s.counts[0].sum() and s.counts[1].sum() == 3
    assert times.tolist() == [6, 7, 8, 9, 10]
    vel = torch.zeros(16, 6)
    robot = SimpleNamespace(
        root_physx_view=SimpleNamespace(
            get_root_velocities=lambda: vel, get_dof_velocities=lambda: torch.zeros(16, 24)
        )
    )
    vel[10] = 1
    s.verify_write(robot, resting)
    assert s.verified[0]["envs"] == 3
    s.check_next_write = True
    vel[13, 0] = 0.2
    with pytest.raises(RuntimeError, match="PhysX"):
        s.verify_write(robot, resting)


def test_lowest_pose_has_a_complete_future_standing_interval(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_support_windows import lowest_start

    q = np.zeros((90, 4))
    q[:, 0] = 1
    m = dict(fps=50, root_rot=q, root_trans_offset=np.zeros((90, 3)))
    z = m["root_trans_offset"][:, 2]
    z[:] = 0.5
    z[16] = 0.32
    z[25] = 0.30
    z[40:60] = 0.7
    assert lowest_start(m) is None
    z[65:] = 0.7
    assert lowest_start(m) == (25, 90)


def test_hold_preserves_every_original_command_and_stops_reference_velocity(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_stand_handoff import HOLD_TICKS, final_pose_hold

    rng = np.random.default_rng(32)
    n = 5
    ref = dict(
        dof_pos=rng.normal(size=(n, 24)),
        dof_vel=rng.normal(size=(n, 24)),
        root_pos_w=rng.normal(size=(n, 3)),
        root_quat_w=np.tile([1.0, 0, 0, 0], (n, 1)),
        future=np.minimum(np.arange(n)[:, None] + np.arange(10), n - 1),
        root_features=rng.normal(size=(n, 90)),
    )
    out = final_pose_hold(ref)
    for k, v in ref.items():
        np.testing.assert_array_equal(out[k][:n], v)
        assert len(out[k]) == n + HOLD_TICKS
    assert np.all(out["dof_vel"][n:] == 0)
    assert np.all(out["dof_pos"][n:] == ref["dof_pos"][-1])
    assert np.all(out["future"][n:] == np.arange(n, n + HOLD_TICKS)[:, None])


def test_floor_phase_rebase_keeps_the_original_preview(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_stand_handoff import remaining_reference

    q = np.arange(14)
    future = np.minimum(q[:, None] + np.arange(10)[None, :], len(q) - 1)
    remaining = remaining_reference(dict(dof_pos=q, future=future), 5)
    np.testing.assert_array_equal(remaining["dof_pos"][remaining["future"]], q[future[5:]])
    with pytest.raises(ValueError):
        remaining_reference(dict(dof_pos=q, future=future), 14)


def test_supported_phase_needs_repeatable_holds_and_loaded_intermediate_starts(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.prepare_floor_phase_replay import phase_candidates

    rows = [
        dict(start_frame=f, seed=s, damping=d, delay_ms=t, controller="teacher", floor_start=True,
             early_peak_nonfoot_weight_fraction=0.01 if f == 10 else 0.6,
             strict_hold=f == 30 and t in (0, 20))
        for f in (0, 10, 20, 30) for s in (0, 1) for d in ("sdk", "nominal") for t in (0, 20, 40)
    ]
    assert phase_candidates(rows) == [0, 20, 30]
    assert phase_candidates([{**r, "strict_hold": r["strict_hold"] and r["seed"] == 0} for r in rows]) == []
    with pytest.raises(ValueError, match="same damping"):
        phase_candidates(rows[:-1])


def test_teacher_trial_rejects_another_runs_outputs(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_trial_stage import verify
    from pm01.paths import digest, write

    stage = tmp_path / "teacher"
    stage.mkdir()
    monkeypatch.setenv("PM01_STAGE_DIR", str(stage))
    monkeypatch.setenv("PM01_STAGE", "teacher")
    monkeypatch.setenv("PM01_GROUP", "expected")
    monkeypatch.setenv("PM01_TOTAL", "600")
    (stage / "train.yaml").write_text(
        "experiment_dir: ${oc.env:PM01_STAGE_DIR}\nmanager_env:\n  commands:\n    motion:\n"
        "      motion_lib_cfg:\n        motion_file: ${oc.env:PM01_WORK}/data/train.pkl\n"
    )
    torch.save({"updates": 0}, stage / "initial.pt")
    (stage / "last.pt").write_bytes((stage / "initial.pt").read_bytes())
    write(tmp_path / "decision.json", {"source_actor_critic_adam_scheduler": digest(stage / "initial.pt")})
    verify(tmp_path, completed=False)
    monkeypatch.setenv("PM01_STAGE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="must agree"):
        verify(tmp_path, completed=False)
    monkeypatch.setenv("PM01_STAGE_DIR", str(stage))
    write(stage / "progress.json", {"updates": 600})
    write(stage / "complete.json", {"updates": 600, "wandb_url": "https://example.org/runs/another-teacher"})
    with pytest.raises(ValueError, match="unused"):
        verify(tmp_path, completed=False)
    with pytest.raises(ValueError, match="completion"):
        verify(tmp_path, completed=True)
    torch.save({"updates": 600}, stage / "update-600.pt")
    (stage / "last.pt").write_bytes((stage / "update-600.pt").read_bytes())
    write(stage / "complete.json", {"updates": 600, "wandb_url": "https://example.org/runs/expected-teacher"})
    verify(tmp_path, completed=True)


def test_floor_prefix_uses_named_joint_scales_and_returns_to_teacher(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_prefix_search import JOINTS, PrefixTeacher, prefix_actions

    # Include an unaffected joint and reverse the control order.
    names = [f"J{i:02d}_{n}" for i, n in enumerate(["WAIST_YAW", *reversed(JOINTS)])]
    sdk = SimpleNamespace(names=names, scale=np.linspace(0.2, 0.7, len(names)))
    offsets = np.zeros((2, len(JOINTS)))
    offsets[:, 0] = [0.18, -0.12]
    correction = prefix_actions(sdk, offsets)
    angle = correction.numpy() * sdk.scale
    np.testing.assert_allclose(angle[[0, 10, 30], -1], [0, 0.18, -0.12], atol=1e-7)
    np.testing.assert_array_equal(angle[:, :-1], 0)
    base_action = torch.ones(1, len(names))
    policy = PrefixTeacher(lambda obs: base_action, 150, correction)
    assert torch.equal(policy.at(None, None, 0, None, sdk), base_action)
    assert torch.equal(policy.at(None, None, 50, None, sdk), base_action)
    with pytest.raises(ValueError):
        prefix_actions(sdk, offsets + 1)


def test_floor_prefix_early_handoff_keeps_actual_switch_tick(monkeypatch, tmp_path):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01 import floor_stand_handoff as handoff
    from pm01.floor_prefix_search import PrefixTeacher

    monkeypatch.setattr(handoff, "strict_rise", lambda sdk: True)
    rise, stand = torch.zeros(1), torch.ones(1)
    correction = torch.zeros(50, 1)
    policy = PrefixTeacher(lambda obs: rise, 130, correction, lambda obs: stand, switch_after_prefix=True)
    data = SimpleNamespace(qpos=np.zeros(31))
    assert torch.equal(policy.at(None, None, 49, data, None), rise)
    assert torch.equal(policy.at(None, None, 50, data, None), stand)
    assert torch.equal(policy.at(None, None, 130, data, None), stand)
    assert policy.source_recovered and policy.switch_tick == 50
