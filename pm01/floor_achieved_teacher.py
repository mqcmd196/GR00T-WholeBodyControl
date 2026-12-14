"""Test a teacher's response to an achieved robot reference using paired physical states."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings
from pm01.floor_approach_command import approach_reference, loaded_hold
from pm01.floor_physical_references import REPLAY_SEEDS
from pm01.floor_pose_transfer import DELAYS, PoseProbe, align_reference
from pm01.floor_stand_handoff import StandHandoff, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.sdk_recovery_distill import fit_output


class PairedCommand(StandHandoff):
    def __init__(self, teacher, boundary, recorded, head):
        super().__init__(teacher, None, boundary)
        self.recorded = recorded
        self.head = head
        self.history = [deque(maxlen=10) for _ in range(5)]
        self.previous = np.zeros(24)
        self.examples = []
        self.reference_offset = []

    def at(self, obs, ref, t, data, sdk):
        driver = super().at(obs, ref, t, data, sdk)
        if t < len(self.recorded["future"]):
            other = sdk.observations(data, self.recorded, t, self.previous, self.history)
            for field in ("actor_obs", "measured_pelvis_vertical", "measured_contact_loads"):
                torch.testing.assert_close(other[field], obs[field], rtol=0, atol=0)
            hidden = []
            with self.head.register_forward_pre_hook(lambda mod, args: hidden.append(args[0])):
                base = self.rise(other)
            residual = driver.clamp(-20, 20) - base
            self.examples.append((hidden[0].reshape(1, -1), residual.reshape(1, 24)))
            self.reference_offset.append(ref["dof_pos"][t] - self.recorded["dof_pos"][t])
        self.previous = driver.flatten().numpy().clip(-20, 20)
        return driver


@torch.inference_mode()
def run(work, capture, output):
    torch.set_num_threads(1)
    if (output / "audit.json").exists():
        raise FileExistsError(output)
    result = read(capture)
    ck, panel = work / "teacher/last.pt", work / "lying-training-panel.json"
    if (
        result["split"] != "train"
        or result["inputs"]["teacher"] != digest(ck)
        or result["inputs"]["panel"] != digest(panel)
        or result["independent_test_used"]
        or not result.get("repair_control")
    ):
        raise ValueError("Expected repaired training references and the original physical teacher")
    rows = {k: v for k, v in result["records"].items() if v["geometry"]["accepted"]}
    panel_rows = {r["key"]: r for r in read(panel)["motions"]}
    needed = {r[n] for r in rows.values() for n in ("donor", "target")}
    if not rows or any(panel_rows[k]["split"] != "train" for k in needed):
        raise ValueError("Expected training-only physical witnesses and matched source commands")
    cfg = settings()
    sdk = PoseProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    refs = load_floor_references(cfg, [panel_rows[k] for k in sorted(needed)] + list(rows.values()))
    actor = load_actor(ck, student=False)
    head = actor.actor_module.network[-1]
    if not isinstance(head, torch.nn.Linear) or head.out_features != len(sdk.q):
        raise ValueError("Expected PM01 direct teacher final action head")
    examples, labels = {}, {}
    for k, r in rows.items():
        target, donor = refs[r["target"]], refs[r["donor"]]
        source_motion, _ = align_reference(donor, target)
        if r["mode"] == "approach":
            source_motion, _ = approach_reference(
                sdk, cfg.manager_env.commands.motion.body_names, target, source_motion
            )
        observed = final_pose_hold(refs[k])
        driver = PairedCommand(actor, len(source_motion["future"]), observed, head)
        sdk.reset_ref, sdk.seed = target, 0
        measured = measure_hold(sdk, cfg, driver, final_pose_hold(source_motion), 0)
        if not loaded_hold(measured) or measured["survival_s"] != r["physical"]["survival_s"]:
            raise ValueError("Paired action labels must come from the witnessed physical rise")
        examples[k] = driver.examples
        delta = torch.cat([y for _, y in driver.examples]).numpy() * sdk.scale
        labels[k] = dict(
            frames=len(delta),
            action_rms_rad=np.sqrt(np.mean(delta**2, axis=0)).tolist(),
            reference_offset_rms_rad=np.sqrt(np.mean(np.asarray(driver.reference_offset) ** 2, axis=0)).tolist(),
        )
    output.mkdir(parents=True, exist_ok=True)
    write(output / "labels.json", labels)
    original = head.weight.clone(), head.bias.clone()
    sdk.reset_ref = None
    folds = {}
    for person in sorted({r["subject"] for r in rows.values()}):
        fit = {k: examples[k] for k, r in rows.items() if person not in (r["subject"], r["donor_subject"])}
        held = [k for k, r in rows.items() if r["subject"] == person]
        if not fit or set(fit).intersection(held):
            raise ValueError("Incomplete person-separated action labels")
        change = fit_output(fit, head)
        head.weight.copy_(original[0] + change[:-1].T)
        head.bias.copy_(original[1] + change[-1])
        torch.save({"weight_delta": change[:-1].T, "bias_delta": change[-1]}, output / f"head-{person}.pt")
        fold = dict(
            fit=sorted(fit),
            held=held,
            delta_norm=float(change.norm()),
            weight_sha256=digest(output / f"head-{person}.pt"),
            cases={},
        )
        for k in held:
            ref = refs[k]
            full = final_pose_hold(ref)
            cases = []
            for seed in REPLAY_SEEDS:
                sdk.seed = seed
                for ms in DELAYS:
                    c = measure_hold(sdk, cfg, StandHandoff(actor, None, len(ref["future"])), full, ms)
                    cases.append(dict(seed=seed, delay_ms=ms, **c))
            fold["cases"][k] = cases
        folds[person] = fold
        write(output / "folds.partial.json", folds)
    totals = {ms: dict(parent=0, candidate=0) for ms in DELAYS}
    gains, losses = [], []
    for fold in folds.values():
        for k, cases in fold["cases"].items():
            old = rows[k]["cases"]
            for a, b in zip(old, cases, strict=True):
                if (a["seed"], a["delay_ms"]) != (b["seed"], b["delay_ms"]):
                    raise ValueError("Reset seeds and latency must be identical")
                total = totals[b["delay_ms"]]
                total["parent"] += int(loaded_hold(a))
                total["candidate"] += int(loaded_hold(b))
            before, after = all(map(loaded_hold, old)), all(map(loaded_hold, cases))
            if before and not after:
                losses.append(k)
            if after and not before:
                gains.append(k)
    people = sorted({rows[k]["subject"] for k in gains})
    eligible = len(people) >= 2 and not losses and all(v["candidate"] >= v["parent"] for v in totals.values())
    write(
        output / "audit.json",
        dict(
            capture=digest(capture),
            source=digest(ck),
            split="train",
            labels=digest(output / "labels.json"),
            folds=folds,
            totals=totals,
            gains=gains,
            losses=losses,
            gained_people=people,
            eligible=eligible,
            gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "capture", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    run(**vars(p.parse_args()))
