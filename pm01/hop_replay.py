"""Measure a standalone SONIC controller on simulated hop commands after distillation."""

import argparse
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import SDKWalk, build_references, settings, simulate, stand_pose
from pm01.fast_command import VariedStandingStart
from pm01.hop_teacher import evaluate_jump
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class HopStart(VariedStandingStart):
    def __init__(self, cfg, pose):
        super().__init__(cfg, pose)
        self.floor = self.m.geom("floor").id
        self.feet = {self.m.body("LINK_FOOT_" + s).id for s in "LR"}
        self.soles = np.flatnonzero(np.isin(self.m.geom_bodyid, list(self.feet)) & (self.m.geom_group == 3))
        if len(self.soles) != 4 or not np.all(self.m.geom_type[self.soles] == mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError("Expected four EDU sole collision boxes")

    def init(self, ref):
        self.heights = []
        self.contacts = []
        self.posture = []
        return super().init(ref)

    def errors(self, data, ref, t):
        g = self.soles
        self.heights.append(
            float((data.geom_xpos[g, 2] - (abs(data.geom_xmat[g, 6:9]) * self.m.geom_size[g]).sum(1)).min())
        )
        self.contacts.append(
            {
                int(self.m.geom_bodyid[c.geom2 if c.geom1 == self.floor else c.geom1])
                for c in data.contact
                if c.dist <= 0 and self.floor in c.geom
            }
        )
        self.posture.append((float(data.qpos[2]), float(data.xmat[self.base, 8])))
        return super().errors(data, ref, t)


@torch.inference_mode()
def run(args):
    cfg = settings()
    torch.set_num_threads(1)
    sdk = HopStart(cfg, stand_pose(SDKWalk(cfg).names))
    actor = load_actor(args.policy)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    spec = read(args.sources)
    motions = {}
    for b in spec["bands"]:
        f = (args.sources.parent / b["reference"]).resolve()
        if b["split"] != "train" or digest(f) != b["sha256"]:
            raise ValueError("Changed command reference")
        motions[str(b["delay_ms"])] = joblib.load(f)
    if set(motions) != {"0", "20", "40"}:
        raise ValueError("Missing command reference for a delay setting")
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), motions)
    rows = []
    for delay in (0, 20, 40):
        ref = refs[str(delay)]
        for setting in ("sdk", "nominal"):
            sdk.kd = nominal.clip(*clamp) if setting == "sdk" else nominal
            for seed in args.seeds:
                sdk.seed = seed
                r = simulate(sdk, cfg, actor, ref, delay // 20)
                r.pop("velocity_xy_m_s")
                outcome = evaluate_jump(
                    sdk.heights, sdk.contacts, sdk.posture, sdk.feet, expected_frames=len(ref["future"])
                )
                rows.append(dict(seed=seed, delay_ms=delay, damping=setting, **r, **outcome))
    write(
        args.out,
        dict(
            policy=digest(args.policy),
            sources=digest(args.sources),
            cases=rows,
            passed=sum(r["completed"] and r["success"] for r in rows),
            conditions=len(rows),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("policy", "sources", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[818541, 71823])
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Expected distinct simulation starts")
    run(args)
