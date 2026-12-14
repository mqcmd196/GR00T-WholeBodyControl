"""Learn physical startup actions under the original floor-motion command and clock."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_approach_command import loaded_hold
from pm01.floor_physical_references import REPLAY_SEEDS
from pm01.floor_pose_transfer import DELAYS, PoseProbe
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.sdk_recovery_distill import fit_output

# Half a second covers the initial loaded transition. Retain ordinary feedback afterwards.
PREFIX_TICKS = 25


def active(tick, height):
    return tick < PREFIX_TICKS and height < 0.45


def feedback_features(actor, obs):
    hidden = []
    with actor.actor_module.network[-1].register_forward_pre_hook(lambda layer, args: hidden.append(args[0])):
        feedback = actor(obs)
    return feedback, hidden[0].reshape(1, -1)


class PhysicalPrefix:
    """Replay captured actions from the source's actual initial state on the raw reference clock."""

    def __init__(self, actor, labels):
        self.actor, self.labels = actor, labels
        self.samples = []

    def at(self, obs, ref, t, data, sdk):
        np.testing.assert_allclose(data.qpos, self.labels["qpos"][t], atol=1e-7, rtol=0)
        np.testing.assert_allclose(data.qvel, self.labels["qvel"][t], atol=1e-6, rtol=0)
        for name in ("actor_obs", "measured_pelvis_vertical", "measured_contact_loads"):
            np.testing.assert_allclose(obs[name].numpy().ravel(), self.labels[name][t], atol=2e-5, rtol=1e-5)
        action = torch.from_numpy(self.labels["action"][t].copy()).reshape(1, -1)
        feedback, hidden = feedback_features(self.actor, obs)
        self.samples.append(
            (hidden, action - feedback.reshape(1, -1)) if active(t, data.xpos[sdk.base, 2]) else None
        )
        return action


class NativePrefix(StandHandoff):
    def __init__(self, actor, boundary, correction):
        super().__init__(actor, None, boundary)
        self.correction = correction

    def at(self, obs, ref, t, data, sdk):
        if t < self.end and active(t, data.xpos[sdk.base, 2]):
            feedback, hidden = feedback_features(self.rise, obs)
            return feedback + hidden @ self.correction[:-1] + self.correction[-1]
        return super().at(obs, ref, t, data, sdk)


def paired_counts(folds, panel):
    totals = {delay: dict(parent=0, candidate=0, total=0) for delay in DELAYS}
    gains, losses = [], []
    for fold in folds.values():
        for key, cases in fold["cases"][panel].items():
            for c in cases:
                part = totals[c["delay_ms"]]
                part["total"] += 1
                for model in ("parent", "candidate"):
                    part[model] += int(loaded_hold(c[model]))
            before = all(loaded_hold(c["parent"]) for c in cases)
            after = all(loaded_hold(c["candidate"]) for c in cases)
            if after and not before:
                gains.append(key)
            if before and not after:
                losses.append(key)
    return dict(totals=totals, gains=gains, losses=losses)


@torch.inference_mode()
def run(work, original_audit, extra_audit, output):
    output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    protocol = read(work / "decision.json")
    checkpoint = work / "teacher/update-2400.pt"
    if digest(checkpoint) != digest(work / "teacher/last.pt") or protocol["independent_test_used"]:
        raise ValueError("Expected the completed on-policy teacher")
    inputs = {
        str(p): digest(p)
        for p in (
            checkpoint,
            work / "achieved-panel.json",
            work / "lying-training-panel.json",
            original_audit,
            extra_audit,
        )
    }
    output_audit = output / "audit.json"
    if output_audit.exists():
        if read(output_audit)["inputs"] != inputs:
            raise ValueError("Existing results use different inputs")
        return
    rows = {r["key"]: r for r in read(work / "achieved-panel.json")["motions"]}
    source = {r["key"]: r for r in read(work / "lying-training-panel.json")["motions"]}
    cfg = settings()
    sdk = PoseProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    actor = load_actor(checkpoint, student=False)
    refs = load_floor_references(cfg, list(rows.values()) + [source[r["parent_key"]] for r in rows.values()])
    examples, receipts = {}, {}
    for group, audit_path, directory in (
        ("original", original_audit, "demonstrations"),
        ("additional", extra_audit, "transfer_demonstrations"),
    ):
        audit = read(audit_path)
        manifest = read(work / directory / "manifest.json")
        keys = {k for k, r in rows.items() if r["cohort"] == group}
        if (
            audit["split"] != "train"
            or audit["independent_test_used"]
            or not audit["eligible"]
            or digest(audit_path) != manifest["audit"]
            or keys != set(audit["accepted"])
        ):
            raise ValueError("Captured motor commands do not match the paired training motions")
        for key in sorted(keys):
            row, demo = rows[key], audit["reports"][key]
            raw = source[row["parent_key"]]
            if (
                row["split"] != "train"
                or raw["split"] != "train"
                or row["source"] != raw["source"]
                or row["subject"] != raw["subject"]
                or digest(demo["path"]) != demo["sha256"]
            ):
                raise ValueError(f"Source mismatch for {key}")
            command = refs[raw["key"]]
            sdk.seed = 0
            with np.load(demo["path"], allow_pickle=False) as archive:
                labels = {
                    k: archive[k]
                    for k in (
                        "action",
                        "qpos",
                        "qvel",
                        "actor_obs",
                        "measured_pelvis_vertical",
                        "measured_contact_loads",
                    )
                }
                if archive["joint_names"].tolist() != list(sdk.names):
                    raise ValueError("Action joint names differ")
            control = PhysicalPrefix(actor, labels)
            horizon = min(PREFIX_TICKS, len(command["future"]), len(labels["action"]))
            status = simulate(sdk, cfg, control, command, 0, steps=horizon)
            # The action that crossed a physical termination threshold is not a feasible training label.
            valid = control.samples if status["completed"] else control.samples[:-1]
            examples[key] = [v for v in valid if v is not None]
            receipts[key] = dict(
                raw=raw["key"],
                person=row["subject"],
                donor_source=row["donor_source"],
                usable=len(examples[key]),
                survived_ticks=len(valid),
                first_failure=status["first_failure"],
            )
    write(output / "prefixes.json", dict(inputs=inputs, recordings=receipts))
    folds = {}
    partial = output / "folds.partial.json"
    if partial.exists():
        saved = read(partial)
        if saved["inputs"] != inputs:
            raise ValueError("Stale partial results")
        folds = saved["folds"]
    for person in sorted({r["subject"] for r in rows.values()}):
        held = sorted(k for k, r in rows.items() if r["subject"] == person)
        if person in folds:
            if (
                not (output / f"head-{person}.pt").exists()
                or digest(output / f"head-{person}.pt") != folds[person]["weights"]
            ):
                raise ValueError("Partial fit weights changed")
            continue
        excluded = {r["source"] for r in source.values() if r["subject"] == person}
        fit = {
            k: v
            for k, v in examples.items()
            if v and rows[k]["subject"] != person and rows[k]["donor_source"] not in excluded
        }
        if not fit:
            raise ValueError("No physically compatible actions from other people")
        delta = fit_output(fit, actor.actor_module.network[-1])
        path = output / f"head-{person}.pt"
        torch.save(delta, path)
        fold = dict(
            held=held,
            fit=sorted(fit),
            samples=sum(len(batch) for batch in fit.values()),
            weights=digest(path),
            cases={"native": {}, "achieved": {}},
        )
        for key in held:
            for panel, ref_key in (("native", rows[key]["parent_key"]), ("achieved", key)):
                ref = refs[ref_key]
                boundary = len(ref["future"])
                full = final_pose_hold(ref)
                cases = []
                for seed in REPLAY_SEEDS:
                    sdk.seed = seed
                    for delay in DELAYS:
                        parent = measure_hold(sdk, cfg, StandHandoff(actor, None, boundary), full, delay)
                        state = sdk.actual_initial.copy()
                        trial = measure_hold(sdk, cfg, NativePrefix(actor, boundary, delta), full, delay)
                        np.testing.assert_array_equal(state, sdk.actual_initial)
                        cases.append(dict(seed=seed, delay_ms=delay, parent=parent, candidate=trial))
                fold["cases"][panel][key] = cases
        folds[person] = fold
        write(partial, dict(inputs=inputs, folds=folds))
    native, achieved = (paired_counts(folds, panel) for panel in ("native", "achieved"))
    people = sorted({rows[k]["subject"] for k in native["gains"]})
    eligible = (
        len(people) >= 2
        and not native["losses"]
        and not achieved["losses"]
        and all(z["candidate"] >= z["parent"] for panel in (native, achieved) for z in panel["totals"].values())
    )
    write(
        output_audit,
        dict(
            inputs=inputs,
            prefix_receipt=digest(output / "prefixes.json"),
            folds=digest(partial),
            native=native,
            achieved=achieved,
            gained_people=people,
            eligible_for_validation=eligible,
            split="train",
            independent_test_used=False,
            gpu_seconds=0,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "original-audit", "extra-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
