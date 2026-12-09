from types import SimpleNamespace

import pytest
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


@pytest.mark.parametrize("measured", [False, True])
def test_distillation_packs_named_isaac_terms_at_reset_and_after_each_step(monkeypatch, tmp_path, measured):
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
            class Scene(dict):
                env_origins = torch.zeros(2, 3)
            self.robot = SimpleNamespace(root_link_pos_w=torch.zeros(2, 3), root_link_lin_vel_w=torch.ones(2, 3))
            self.scene = Scene(robot=SimpleNamespace(data=self.robot))

        def step(self, action):
            assert action.shape == (2, 24)
            self.tick += 1
            self.robot.root_link_pos_w[:, 2] = self.tick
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
            if measured and self is teacher:
                pelvis = state["measured_pelvis_vertical"]
                torch.testing.assert_close(pelvis[:, 0, 0], token[:, 0])
                torch.testing.assert_close(pelvis[:, 0, 1], torch.ones(len(token)))
            else:
                assert "measured_pelvis_vertical" not in state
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
        teacher_pelvis=measured,
        steps=3,
        pack_tokenizer=pack_reference_tokenizer,
    )
    torch.testing.assert_close(pack_reference_tokenizer(obs["tokenizer"]), inputs + 3)
    assert metrics["labeled_states"] == 6


def test_motion_count_order_is_independent_of_library_order():
    from pm01.knee_distillation import grouped_counts

    knee = {"knee_2", "knee_1"}
    per_motion = {"run": 7, "walk": 13, "knee_2": 11, "knee_1": 5}
    assert grouped_counts(per_motion, knee) == [20, 5, 11]


def test_reverse_floor_windows_need_standing_before_the_deepest_low_pose():
    import numpy as np
    from pm01.reverse_floor_windows import lowering_span

    height = np.full(260, 0.53)
    up = np.full(260, 0.7)
    height[:25], up[:25] = 0.7, 1.0
    height[[29, 224, 225]], up[[29, 224, 225]] = [0.4, 0.32, 0.30], 0.3
    assert lowering_span(height, up) == (0, 224)
    up[20] = 0.5
    assert lowering_span(height, up) is None


def test_running_review_keeps_unevaluated_perturbations_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01 import run_course
    from pm01.knee_student_review import review_running
    from pm01.paths import digest, read, write

    work = tmp_path / "training"
    output = tmp_path / "sdk"
    bundle = tmp_path / "bundle"
    reference = bundle / "references/run-2p2.npz"
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b"packed reference")
    write(work / "running_reference.json", {"source_sha256": digest(reference)})
    (work / "distill").mkdir()
    hashes = {}
    for step in (400, 600):
        p = work / f"distill/update-{step}.pt"
        p.write_bytes(str(step).encode())
        hashes[str(step)] = digest(p)
    write(work / "distill/complete.json", {"updates": 600, "checkpoints": hashes})
    write(
        output / "evaluation.json", {"selected": 400, "milestones": {k: {"sha256": v} for k, v in hashes.items()}}
    )

    def fake_course(bundle, policy, ref, target):
        folder = target.parent / f"course-audit-{digest(policy)[:12]}-{digest(ref)[:12]}"
        cases = [
            dict(damping=d, delay_ms=ms, completed=True, sustained_2mps=ms == 40)
            for d in ("nominal", "sdk")
            for ms in (0, 20, 40)
        ]
        write(
            folder / "baseline.json",
            dict(policy_sha256=digest(policy), packed_reference_sha256=digest(ref), cases=cases),
        )
        write(folder / "decision.json", dict(accepted=False, stage="baseline"))

    monkeypatch.setattr(run_course, "prepare_course", fake_course)
    review_running(work, output, bundle)
    result = read(output / "running-evaluation.json")
    assert set(result["checkpoints"]) == {"400", "600"}
    for checks in result["checkpoints"].values():
        assert checks["sustained"] == 2 and checks["perturbed_evaluated"] == 0


def test_grouped_imitation_preserves_loss_mass_despite_different_episode_lengths():
    from pm01.sonic_action_imitation import rollout_weights

    mass = torch.tensor([0.60, 0.25, 0.15])
    for ids, expected in [([2, 0, 1, 2, 2, 2, 2], mass), ([0, 0, 2], torch.tensor([0.8, 0.0, 0.2]))]:
        ids = torch.tensor(ids)
        weights, counts, share = rollout_weights(ids, mass)
        measured = torch.zeros(3).scatter_add_(0, ids, weights) / len(ids)
        torch.testing.assert_close(measured, expected)
        torch.testing.assert_close(share, expected)
        assert counts.tolist() == [int((ids == i).sum()) for i in range(3)]


def test_handoff_bundle_requires_the_measured_weights_and_complete_paired_trials(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setenv("PM01_WORK", str(tmp_path))
    from pm01.floor_stand_handoff import export_command
    from pm01.paths import digest, read, write

    parent, rise = tmp_path / "parent.pt", tmp_path / "rise.pt"
    parent.write_bytes(b"ordinary")
    rise.write_bytes(b"rising")
    panel, report, output = tmp_path / "panel.json", tmp_path / "report.json", tmp_path / "command"
    write(panel, {"motions": [{"key": c, "subject": c, "split": "validation"} for c in ("A", "B")]})
    cases = [
        dict(clip=c, seed=0, damping=d, delay_ms=ms, controller=n, start_frame=0,
             floor_start=True, source_recovered=True, strict_hold=n == "student_handoff",
             source_ticks=50, switch_tick=50, hold_ticks=100, upright_feet_only_ticks=100, max_drift_m=0.1)
        for c in ("A", "B") for d in ("nominal", "sdk") for ms in (0, 20, 40) for n in ("sonic", "student_handoff")
    ]
    result = dict(sonic=digest(parent), rise_sonic=digest(rise), plan=digest(panel), split="validation", hold_ticks=100)
    write(report, dict(**result, cases=cases[:-1]))
    with pytest.raises(ValueError, match="complete paired"):
        export_command(output, panel, report, parent, rise)
    assert not output.exists()
    write(report, dict(**result, cases=cases))
    export_command(output, panel, report, parent, rise)
    export_command(output, panel, report, parent, rise)
    assert read(output / "manifest.json")["command_holds"] == 12
    rise.write_bytes(b"different")
    with pytest.raises(ValueError, match="weights and validation panel"):
        export_command(output, panel, report, parent, rise)
