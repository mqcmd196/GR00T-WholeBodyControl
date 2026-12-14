"""Verify per-trajectory actuator feedforward and collect ordinary teacher training labels."""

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


class CaptureCommands(StandHandoff):
    def __init__(self, actor, end, achieved):
        super().__init__(actor, None, end)
        self.achieved = achieved
        self.history = [deque(maxlen=10) for _ in range(5)]
        self.previous = np.zeros(24)
        self.samples = []

    def at(self, obs, ref, t, data, sdk):
        driver = super().at(obs, ref, t, data, sdk).clamp(-20, 20)
        if t < len(self.achieved["future"]):
            observed = sdk.observations(data, self.achieved, t, self.previous, self.history)
            for key in ("actor_obs", "measured_pelvis_vertical", "measured_contact_loads"):
                torch.testing.assert_close(observed[key], obs[key], rtol=0, atol=0)
            ordinary = self.rise(observed)
            sample = {k: v.flatten().numpy().copy() for k, v in observed.items()}
            sample.update(
                action=driver.flatten().numpy().copy(),
                feedback=ordinary.flatten().numpy().copy(),
                qpos=data.qpos.copy(),
                qvel=data.qvel.copy(),
            )
            self.samples.append(sample)
        self.previous = driver.flatten().numpy().copy()
        return driver


class MotorReference(StandHandoff):
    def __init__(self, teacher, end, offset_rad):
        super().__init__(teacher, None, end)
        self.offset_rad = offset_rad
        self.clipped_ticks = 0

    def at(self, obs, ref, t, data, sdk):
        feedback = super().at(obs, ref, t, data, sdk)
        action = feedback + feedback.new_tensor(self.offset_rad[min(t, len(self.offset_rad) - 1)] / sdk.scale)
        self.clipped_ticks += int((action.abs() > 20).any())
        return action


@torch.inference_mode()
def run(work, capture, output):
    torch.set_num_threads(1)
    if (output / "audit.json").exists():
        raise FileExistsError(output)
    source = read(capture)
    ck, panel = work / "teacher/last.pt", work / "lying-training-panel.json"
    if (
        source["split"] != "train"
        or source["independent_test_used"]
        or not source.get("repair_control")
        or source["inputs"]["teacher"] != digest(ck)
        or source["inputs"]["panel"] != digest(panel)
    ):
        raise ValueError("Expected the original floor teacher and its corrected training capture")
    rows = {k: r for k, r in source["records"].items() if r["geometry"]["accepted"]}
    pool = {r["key"]: r for r in read(panel)["motions"]}
    needed = {r[field] for r in rows.values() for field in ("target", "donor")}
    if not rows or any(r["split"] != "train" for r in list(rows.values()) + [pool[k] for k in needed]):
        raise ValueError("All donor, reset and achieved trajectories must belong to the training split")
    cfg = settings()
    sdk = PoseProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    feedback = load_actor(ck, student=False)
    refs = load_floor_references(cfg, [pool[k] for k in sorted(needed)] + list(rows.values()))
    directory = output / "demonstrations"
    directory.mkdir(parents=True, exist_ok=True)
    reports, accepted = {}, []
    totals = {ms: dict(parent=0, candidate=0) for ms in DELAYS}
    for key, row in rows.items():
        if row["subject"] == row["donor_subject"] or row["source"] == row["donor_source"]:
            raise ValueError("Expected independent donor and recipient sources")
        target = refs[row["target"]]
        donor, _ = align_reference(refs[row["donor"]], target)
        if row["mode"] == "approach":
            donor, _ = approach_reference(sdk, cfg.manager_env.commands.motion.body_names, target, donor)
        full = final_pose_hold(refs[key])
        collector = CaptureCommands(feedback, len(donor["future"]), full)
        sdk.seed, sdk.reset_ref = 0, target
        driver = measure_hold(sdk, cfg, collector, final_pose_hold(donor), 0)
        if not loaded_hold(driver) or driver["survival_s"] != row["physical"]["survival_s"]:
            raise ValueError("Original demonstrated rise was not reproduced")
        data = {k: np.stack([s[k] for s in collector.samples]) for k in collector.samples[0]}
        data["offset_rad"] = (data["action"].astype(float) - data["feedback"]) * sdk.scale
        np.testing.assert_allclose(data["feedback"] + data["offset_rad"] / sdk.scale, data["action"], atol=1e-7)
        extra = len(full["future"]) - len(data["action"])
        if extra not in (0, 1):
            raise ValueError(f"Unexpected achieved-reference timing discrepancy of {extra} ticks")
        path = directory / (key + ".npz")
        np.savez_compressed(path, **data, joint_names=sdk.names)
        sdk.reset_ref = None
        previous = {(c["seed"], c["delay_ms"]): c for c in row["cases"]}
        cases = []
        for seed in REPLAY_SEEDS:
            sdk.seed = seed
            for ms in DELAYS:
                controller = MotorReference(feedback, len(refs[key]["future"]), data["offset_rad"])
                score = measure_hold(sdk, cfg, controller, full, ms)
                cases.append(dict(seed=seed, delay_ms=ms, clipped_ticks=controller.clipped_ticks, **score))
                totals[ms]["parent"] += int(loaded_hold(previous[seed, ms]))
                totals[ms]["candidate"] += int(loaded_hold(score))
        qualifies = (
            row["initial_height_change_m"] <= 0.005
            and row["initial_joint_change_rad"] <= 0.05
            and all(map(loaded_hold, cases))
        )
        if qualifies:
            accepted.append(key)
        reports[key] = dict(
            subject=row["subject"],
            source=row["source"],
            donor_source=row["donor_source"],
            path=str(path.resolve()),
            sha256=digest(path),
            frames=len(data["action"]),
            extra_hold_ticks=extra,
            source_ticks=len(refs[key]["future"]),
            rms_offset_rad=float(np.sqrt(np.mean(data["offset_rad"] ** 2))),
            cases=cases,
            qualifies=qualifies,
        )
        write(output / "partial.json", reports)
    people = sorted({reports[k]["subject"] for k in accepted})
    eligible = len(people) >= 2 and all(v["candidate"] > v["parent"] for v in totals.values())
    write(
        output / "audit.json",
        dict(
            teacher=digest(ck),
            capture=digest(capture),
            reports=reports,
            totals=totals,
            people=people,
            accepted=accepted,
            eligible=eligible,
            split="train",
            gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "capture", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
