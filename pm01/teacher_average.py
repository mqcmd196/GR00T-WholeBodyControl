"""Inference-only midpoint of two consecutive direct-teacher policy checkpoints."""

import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pm01.pipeline import digest
from pm01.retention_trial import verify_state
from pm01.verify_recipe import require

INTERFACE = ("actor_module.action_scale", "actor_module.action_offset")


def _policy(path, step, expected_sha, schema):
    require(path.is_file() and not path.is_symlink() and digest(path) == expected_sha, f"Changed source: {path}")
    verify_state(path, step)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    require(set(state) == {"policy", "critic", "optimizer", "scheduler", "updates"}, "Unexpected teacher state")
    policy = state["policy"]
    require(isinstance(policy, dict) and policy.keys() == schema.keys(), "Unexpected direct teacher policy keys")
    for key, reference in schema.items():
        value = policy[key]
        require(
            isinstance(value, torch.Tensor)
            and value.layout == torch.strided
            and value.shape == reference.shape
            and value.dtype == reference.dtype == torch.float32
            and torch.isfinite(value).all(),
            f"Invalid direct teacher tensor: {key}",
        )
        if key in INTERFACE:
            require(torch.equal(value, reference), f"Changed direct teacher interface: {key}")
    return policy


def _render(before, after, step, before_sha, after_sha):
    from pm01.models import build

    require(type(step) is int and step in (22000, 24000), "Expected a 22000 or 24000 endpoint")
    require(before.parent.resolve() == after.parent.resolve(), "Expected checkpoints from the same trial")
    with torch.random.fork_rng(devices=[]):
        schema = build(student=False).state_dict()
    previous = _policy(before, step - 2000, before_sha, schema)
    current = _policy(after, step, after_sha, schema)
    policy = {}
    for key in schema:
        if key.startswith("actor_module.network."):
            policy[key] = previous[key] * 0.5 + current[key] * 0.5
        else:
            require(key == "std" or key in INTERFACE, f"Unknown key: {key}")
            policy[key] = current[key].clone()
    provenance = dict(
        method="direct_teacher_network_midpoint",
        inference_only=True,
        before_step=step - 2000,
        step=step,
        before_sha=before_sha,
        after_sha=after_sha,
    )
    stream = BytesIO()
    torch.save(dict(policy=policy, provenance=provenance), stream)
    return stream.getvalue(), provenance


def _receipt(out, archive, provenance):
    require(out.is_file() and not out.is_symlink(), f"Expected a saved average: {out}")
    actual = digest(out)
    require(actual == hashlib.sha256(archive).hexdigest(), f"Changed average or provenance: {out}")
    return dict(**provenance, sha256=actual)


def create_average(before, after, out, *, step, before_sha, after_sha):
    """Publish a new policy atomically; even a concurrent writer cannot be overwritten."""
    archive, provenance = _render(before, after, step, before_sha, after_sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        pending = Path(temp) / "average.pt"
        pending.write_bytes(archive)
        out.hardlink_to(pending)
    return _receipt(out, archive, provenance)


def verify_average(before, after, out, *, step, before_sha, after_sha):
    """Rebuild the canonical archive from both pinned sources and compare every byte."""
    archive, provenance = _render(before, after, step, before_sha, after_sha)
    return _receipt(out, archive, provenance)
