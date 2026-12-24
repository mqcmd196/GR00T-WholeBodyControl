"""Benchmark straight running from native references or independently varied official standing poses."""

import argparse
from pathlib import Path
import tempfile

import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.evaluate import (
    OfficialStand,
    SDKWalk,
    build_references,
    settings,
    simulate,
    stand_pose,
    with_standing_start,
)
from pm01.modalities import load_actor
from pm01.native_run_command import generate, load_reference
from pm01.paths import SDK, digest, write


class VariedStandingStart(OfficialStand):
    def init(self, ref):
        d = super().init(ref)
        rng = np.random.default_rng(self.seed)
        legs = [
            self.q[i]
            for i, n in enumerate(self.names)
            if n.split("_", 1)[1].startswith(("HIP_", "KNEE_", "ANKLE_"))
        ]
        if len(legs) != 12:
            raise ValueError(f"Expected 12 leg joints in SDK mapping, found {len(legs)}")
        d.qpos[legs] += rng.uniform(-0.012, 0.012, 12)
        turn = Rotation.from_rotvec([*rng.uniform(-0.012, 0.012, 2), 0])
        base = Rotation.from_quat(d.qpos[3:7], scalar_first=True)
        d.qpos[3:7] = (base * turn).as_quat(scalar_first=True)
        mujoco.mj_forward(self.m, d)
        ground = self.m.geom("floor").id
        feet = [self.m.body("LINK_FOOT_" + side).id for side in ("L", "R")]
        geoms = np.flatnonzero(np.isin(self.m.geom_bodyid, feet) & (self.m.geom_contype != 0))
        d.qpos[2] -= min(
            mujoco.mj_geomDistance(self.m, d, ground, int(g), 2.0, None) for g in geoms
        )
        mujoco.mj_forward(self.m, d)
        return d


def score(sdk, cfg, actor, ref, effective, entry, *, record_velocity=False):
    result = simulate(
        sdk,
        cfg,
        actor,
        ref,
        effective // 20,
        steps=500 + entry,
        record_flight=True,
        flight_start=150 + entry,
    )
    speed = np.asarray(result["velocity_xy_m_s"])[150 + entry : 450 + entry, 0]
    if not record_velocity:
        del result["velocity_xy_m_s"]
    med, low = np.quantile(speed, [0.5, 0.1]) if len(speed) == 300 else (None, None)
    result.update(
        median_mps=med,
        p10_mps=low,
        sustained=bool(result["completed"] and med is not None and med >= 2 and low >= 1.7),
    )
    return result


def run(a, *, record_velocity=False):
    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    actor = load_actor(a.policy)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    cases = []
    report = dict(command_mps=2.2, policy_sha256=digest(a.policy), seeds=a.seeds, cases=cases)
    fixed = None
    entry = 0
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        folder = Path(tmp)
        if a.run_reference:
            item, meta, _ = load_reference(a.run_reference, SDK, 10)
            plain = build_references(cfg, folder, {"run": item})["run"]
            stand = stand_pose(sdk.names)
            fixed = with_standing_start(
                OfficialStand(cfg, stand), plain, cfg.manager_env.commands.motion.body_names
            )
            sdk = VariedStandingStart(cfg, stand)
            entry = len(fixed["future"]) - len(plain["future"])
            report.update(
                reference_start="perturbed physical standing start",
                packed_sha256=digest(a.run_reference),
                reference_seed=meta["reference_seed"],
                entry_frames=entry,
            )
        else:
            report.update(
                reference_start="native reference pose and velocity", prior_sha256=digest(a.prior)
            )
        for seed in a.seeds:
            ref = fixed
            source_failure = None
            if fixed is None:
                try:
                    item, _, _ = generate(SDK, a.gait, a.prior, seed)
                    ref = build_references(cfg, folder, {"run": item})["run"]
                except ValueError as exc:
                    source_failure = str(exc)
            else:
                sdk.seed = seed
            for damping, kd in [("nominal", nominal), ("sdk", nominal.clip(*clamp))]:
                sdk.kd = kd
                for delay in (0, 20, 40):
                    prior_outputs = {}
                    for mode in a.buffer:
                        added = max(0, 20 - delay) if mode == "floor20" else 0
                        effective = delay + added
                        if effective not in prior_outputs:
                            if source_failure is not None:
                                result = dict(
                                    completed=False,
                                    survival_s=0.0,
                                    median_mps=None,
                                    p10_mps=None,
                                    sustained=False,
                                    failure=source_failure,
                                )
                            else:
                                result = score(
                                    sdk, cfg, actor, ref, effective, entry, record_velocity=record_velocity
                                )
                            prior_outputs[effective] = result
                        cases.append(
                            dict(
                                seed=seed,
                                mode=mode,
                                external_delay_ms=delay,
                                added_buffer_ms=added,
                                damping=damping,
                                **prior_outputs[effective],
                            )
                        )
            write(a.output.with_suffix(".partial.json"), report)
    write(a.output, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("gait", "prior", "run-reference", "policy", "output"):
        p.add_argument("--" + name, type=Path, required=name in ("policy", "output"))
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--buffer", choices=["none", "floor20"], nargs="+", default=["floor20"])
    args = p.parse_args()
    if bool(args.prior) != bool(args.gait) or bool(args.gait) == bool(args.run_reference):
        p.error("Use --gait plus --prior, or --run-reference")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
