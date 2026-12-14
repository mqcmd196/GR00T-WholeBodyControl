"""Build train-only stationary starts and verified joint-action demonstrations for direct recovery."""

import argparse
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_approach_command import loaded_hold
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import advance
from pm01.roll_righting_feedback import split_recordings
from pm01.roll_to_knee import KneeProbe
from pm01.sdk_getup_batch import SDKBatch, features, measurements


def robot(cfg):
    s = KneeProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    s.kd = s.kd.clip(*clamp)
    return s


def captured_features(record, scale):
    h = record["actor_obs"]
    # Last measured samples of the five ten-tick history blocks.
    return np.concatenate(
        (
            h[:, 246:270],
            h[:, 486:510] / 8,
            h[:, 726:750] * scale,
            -h[:, 777:780],
            h[:, 27:30] / 5,
            record["measured_pelvis_vertical"],
        ),
        axis=1,
    ).astype(np.float32)


@torch.inference_mode()
def prepare(roll_panel, knee_panel, knee_controls, checkpoint, demo_audit, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "dataset.npz").exists():
        raise FileExistsError(output)
    cfg = settings()
    s = robot(cfg)
    rows = read(roll_panel)["motions"]
    fit, res = split_recordings(rows)
    assert len(fit) == 3 and res == "A416"
    rolls = [r for r in rows if r["key"] in fit]
    controls = read(knee_controls)["cases"]
    knees = [r for r in read(knee_panel)["motions"] if r["key"] in controls and r["split"] == "train"]
    assert len(knees) == 6
    seen = {"A217", "A475", "LAFAN_subject4", "A500", "A501", "A305", res}
    if seen.intersection(r["subject"] for r in rolls + knees):
        raise ValueError("Previously evaluated person in training input")
    refs = load_floor_references(cfg, rolls + knees)
    init = {}
    for group, panel in (("roll", rolls), ("knee", knees)):
        states = []
        for r in panel:
            ref = refs[r["key"]]
            s.seed = 0
            s.reset_ref = ref
            states.append(s.init(ref).qpos.copy())
        init[group] = np.stack(states)
    obs = []
    acts = []
    qpos = []
    qvel = []
    prev = []
    sources = []

    def add(x, y, q, dq, previous, key, person, donor, kind):
        if (
            len(x) < 100
            or x.shape != (len(y), 80)
            or not all(np.isfinite(z).all() for z in (x, y, q, dq, previous))
        ):
            raise ValueError(key)
        sources.append(dict(key=key, person=person, donor=donor, kind=kind, frames=len(x)))
        obs.append(x)
        acts.append((np.clip(s.offset + y * s.scale, *s.limits) - s.offset).astype(np.float32))
        qpos.append(q)
        qvel.append(dq)
        prev.append(previous)

    audit = read(demo_audit)
    if audit["split"] != "train" or audit["independent_test_used"] or not audit["eligible"]:
        raise ValueError("Unverified demo set")
    hashes = {}
    for key in audit["accepted"]:
        r = audit["reports"][key]
        who = r["subject"]
        donor = Path(r["donor_source"]).stem.split("__")[-1]
        if who in seen or donor in seen:
            continue
        path = Path(r["path"])
        if digest(path) != r["sha256"] or not all(loaded_hold(c) for c in r["cases"]):
            raise ValueError(key)
        hashes[str(path)] = r["sha256"]
        with np.load(path, allow_pickle=False) as item:
            assert item["joint_names"].tolist() == s.names
            x = captured_features(item, s.scale)
            np.testing.assert_allclose(x[:, :24], item["qpos"][:, s.q] - s.offset, atol=2e-6)
            np.testing.assert_allclose(x[:, 24:48], item["qvel"][:, s.dq] / 8, atol=2e-6)
            np.testing.assert_allclose(x[:, 78], item["qpos"][:, 2], atol=2e-6)
            add(
                x,
                item["action"],
                item["qpos"],
                item["qvel"],
                item["actor_obs"][:, 726:750],
                key,
                who,
                donor,
                "floor",
            )
    if not sources:
        raise ValueError("No verified floor actions")
    actor = load_actor(checkpoint)
    for r in knees:
        k = r["key"]
        ref = refs[k]
        full = final_pose_hold(ref)
        s.reset_ref = ref
        s.seed = 0
        s.command = full
        s.clock = np.arange(len(full["future"]))
        samples = []

        class Record(StandHandoff):
            def at(self, ob, rr, t, data, sdk):
                a = super().at(ob, rr, t, data, sdk)
                prior = ob["actor_obs"].flatten().numpy()[726:750]
                samples.append(
                    (
                        features(sdk, data, prior),
                        a.flatten().numpy().clip(-20, 20),
                        data.qpos.copy(),
                        data.qvel.copy(),
                        prior.copy(),
                    )
                )
                return a

        c = measure_hold(s, cfg, Record(actor, None, len(ref["future"])), full, 0)
        old = next(h["case"] for h in controls[k] if h["seed"] == 0)
        if not c["strict_hold"] or any(c[name] != val for name, val in old.items() if name in c):
            raise ValueError("Knee control mismatch " + k)
        add(*map(np.stack, zip(*samples, strict=True)), k, r["subject"], r["subject"], "knee")
    batch = SDKBatch(s, 2, 2, output / "native")
    parity = []
    for i, key in enumerate((fit[0], knees[0]["key"])):
        s.reset_ref = refs[key]
        s.seed = 0
        data = s.init(refs[key])
        batch.reset_one(i, data.qpos, data.qvel, np.zeros(24))
        parity.append(data)
    rng = np.random.default_rng(756514)
    worst = 0.0
    for _ in range(20):
        a = rng.uniform(-2, 2, (2, 24))
        state = batch.step(a)
        for i, data in enumerate(parity):
            advance(s, data, a[i], deque())
            np.testing.assert_allclose(batch.data[i].qpos, data.qpos, rtol=0, atol=1e-10)
            np.testing.assert_allclose(batch.data[i].qvel, data.qvel, rtol=0, atol=1e-9)
            expected = np.r_[features(s, data, a[i]), measurements(s, data)]
            np.testing.assert_allclose(state[i], expected, rtol=1e-5, atol=2e-5)
            worst = max(worst, float(abs(expected - state[i]).max()))
    f = output / "dataset.npz"
    np.savez_compressed(
        f,
        obs=np.concatenate(obs),
        labels=np.concatenate(acts),
        qpos=np.concatenate(qpos),
        qvel=np.concatenate(qvel),
        previous=np.concatenate(prev),
        roll=init["roll"],
        knee=init["knee"],
        lengths=np.array([len(x) for x in obs]),
        names=s.names,
    )
    write(
        output / "dataset.json",
        dict(
            dataset=digest(f),
            roll_panel=digest(roll_panel),
            knee_panel=digest(knee_panel),
            knee_controls=digest(knee_controls),
            knee_policy=digest(checkpoint),
            demonstrations=digest(demo_audit),
            files=hashes,
            fit=fit,
            reserved=res,
            excluded=sorted(seen),
            roll_people=[r["subject"] for r in rolls],
            knee_keys=[r["key"] for r in knees],
            sources=sources,
            frames=sum(len(x) for x in obs),
            parity=dict(robots=2, steps=20, substeps=10, features_max_error=worst),
            mujoco=mujoco.__version__,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("roll-panel", "knee-panel", "knee-controls", "checkpoint", "demo-audit", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
