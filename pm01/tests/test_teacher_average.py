import json

import pytest
import torch

from pm01.pipeline import digest
from pm01.retention_trial import verify_state
from pm01.teacher_average import create_average, verify_average


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    folder = tmp_path_factory.mktemp("teacher")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PM01_WORK", str(folder))
        from pm01.models import build

        with torch.random.fork_rng(devices=[]):
            policy = build(student=False).state_dict()
        for step, value in ((20000, 0.125), (22000, 0.25), (24000, 0.5)):
            for name, tensor in policy.items():
                if name.startswith("actor_module.network.") or name == "std":
                    tensor.fill_(value)
            state = dict(
                policy=policy,
                updates=step,
                scheduler=dict(last_epoch=step),
                optimizer=dict(state=1),
                critic=dict(bias=1),
            )
            torch.save(state, folder / ("initial.pt" if step == 20000 else f"update-{step}.pt"))
        yield folder


def pair(trial, step=22000):
    before = trial / ("initial.pt" if step == 22000 else "update-22000.pt")
    after = trial / f"update-{step}.pt"
    return dict(before=before, after=after, step=step, before_sha=digest(before), after_sha=digest(after))


@pytest.mark.parametrize("step, midpoint, later", [(22000, 0.1875, 0.25), (24000, 0.375, 0.5)])
def test_midpoint_is_inference_only_and_loads_in_controller(trial, tmp_path, step, midpoint, later):
    from pm01.modalities import load_actor

    inputs = pair(trial, step)
    out = tmp_path / "out" / "teacher.pt"
    receipt = create_average(out=out, **inputs)
    assert verify_average(out=out, **inputs) == json.loads(json.dumps(receipt))
    assert receipt["sha256"] == digest(out)
    assert receipt["step"] == step and receipt["before_step"] == step - 2000
    assert receipt["before_sha"] == inputs["before_sha"] and receipt["after_sha"] == inputs["after_sha"]
    assert receipt["inference_only"] is True
    saved = torch.load(out, weights_only=True, map_location="cpu")
    assert set(saved) == {"policy", "provenance"}
    assert {**saved["provenance"], "sha256": digest(out)} == receipt
    with pytest.raises(ValueError, match="scheduler"):
        verify_state(out, step)
    policy = saved["policy"]
    source = torch.load(inputs["before"], weights_only=True, map_location="cpu")["policy"]
    for key, value in policy.items():
        if key.startswith("actor_module.network."):
            assert (value == midpoint).all()
        elif key == "std":
            assert (value == later).all()
        else:
            assert torch.equal(value, source[key])
    with torch.no_grad():
        actor = load_actor(out, student=False)
        actions = actor(dict(actor_obs=torch.zeros(2, 1, 780), tokenizer=torch.zeros(2, 1, 631)))
        assert actions.shape == (2, 1, 24) and torch.isfinite(actions).all()
    with pytest.raises(FileExistsError):
        create_average(out=out, **pair(trial, 46000 - step))
    assert digest(out) == receipt["sha256"]


def test_rejects_unpinned_misordered_and_mixed_trials(trial, tmp_path):
    inputs = pair(trial)
    out = tmp_path / "teacher.pt"
    other = tmp_path / "initial.pt"
    other.hardlink_to(inputs["before"])
    for change in (
        dict(before_sha=None),
        dict(after_sha="changed"),
        dict(step=20000),
        dict(step=24000),
        dict(before=other),
        dict(after=trial / "update-24000.pt", after_sha=digest(trial / "update-24000.pt")),
    ):
        with pytest.raises(ValueError):
            create_average(out=out, **{**inputs, **change})
        assert not out.exists()


@pytest.mark.parametrize(
    "problem", ["scheduler", "state", "unknown", "missing", "dtype", "shape", "nonfinite", "scale", "offset"]
)
def test_rejects_invalid_sources_even_when_hash_matches(trial, tmp_path, problem):
    inputs = pair(trial)
    before = tmp_path / "initial.pt"
    before.hardlink_to(inputs["before"])
    after = tmp_path / "update-22000.pt"
    state = torch.load(inputs["after"], weights_only=True, map_location="cpu")
    policy = state["policy"]
    weight = "actor_module.network.0.weight"
    if problem == "scheduler":
        state["scheduler"]["last_epoch"] -= 1
    elif problem == "state":
        state["arm_tracking"] = {}
    elif problem == "unknown":
        policy["actor_module.network.99.bias"] = torch.zeros(24)
    elif problem == "missing":
        del policy[weight]
    elif problem == "dtype":
        policy[weight] = policy[weight].double()
    elif problem == "shape":
        policy[weight] = policy[weight].T
    elif problem == "nonfinite":
        policy[weight][0, 0] = torch.inf
    else:
        policy[f"actor_module.action_{problem}"][0] += 1
    torch.save(state, after)
    out = tmp_path / "teacher.pt"
    inputs.update(before=before, after=after, after_sha=digest(after))
    with pytest.raises(ValueError):
        create_average(out=out, **inputs)
    assert not out.exists()


def test_reverification_recomputes_weights_and_provenance(trial, tmp_path):
    inputs = pair(trial)
    out = tmp_path / "teacher.pt"
    create_average(out=out, **inputs)
    with pytest.raises(ValueError, match="Changed source"):
        verify_average(out=out, **{**inputs, "before_sha": inputs["after_sha"]})
    with pytest.raises(ValueError, match="Changed average"):
        verify_average(out=out, **pair(trial, 24000))
    for problem in ("weights", "provenance", "extra"):
        saved = torch.load(out, weights_only=True, map_location="cpu")
        if problem == "weights":
            saved["policy"]["actor_module.network.9.bias"][0] += 1
        elif problem == "provenance":
            saved["provenance"]["step"] = 24000
        else:
            saved["optimizer"] = {}
        changed = tmp_path / f"{problem}.pt"
        with changed.open("xb") as stream:
            torch.save(saved, stream)
        with pytest.raises(ValueError, match="Changed average"):
            verify_average(out=changed, **inputs)
