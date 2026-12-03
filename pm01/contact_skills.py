"""Measure SDK foot clearance, landing and rising from the floor with an exact PM01 reference."""

import argparse
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import SDKWalk, build_references, settings, simulate
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class ContactSDK(SDKWalk):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.floor = self.m.geom("floor").id
        feet = [self.m.body("LINK_FOOT_" + side).id for side in "LR"]
        self.soles = np.flatnonzero(np.isin(self.m.geom_bodyid, feet) & (self.m.geom_group == 3))
        assert len(self.soles) == 4 and np.all(self.m.geom_type[self.soles] == int(mujoco.mjtGeom.mjGEOM_BOX))

    def errors(self, d, ref, t):
        g = self.soles
        clearance = (
            d.geom_xpos[g, 2] - (abs(d.geom_xmat[g].reshape(-1, 3, 3)[:, 2]) * self.m.geom_size[g]).sum(axis=1)
        ).min()
        contact = any(c.dist <= 0 and self.floor in (c.geom1, c.geom2) for c in d.contact)
        self.observed.append((contact, float(clearance), d.xpos[self.base, 2], d.xmat[self.base, 8]))
        return super().errors(d, ref, t)


def events(observed):
    a = np.asarray(observed)
    contacts = a[:, 0].astype(bool)
    indices = np.flatnonzero(contacts)
    flights = []
    if len(indices):
        for takeoff in np.flatnonzero(contacts[:-1] & ~contacts[1:]) + 1:
            land = np.searchsorted(indices, takeoff)
            end = indices[land] if land < len(indices) else len(a)
            peak = float(a[takeoff:end, 1].max())
            flights.append(
                dict(start=int(takeoff), ticks=int(end - takeoff), peak_m=peak, landed=bool(end < len(a)))
            )
    low = np.flatnonzero(a[:, 2] < 0.45)
    up = (a[:, 2] > 0.65) & (a[:, 3] > 0.85)
    recovered = bool(len(low) and len(up) - low[0] >= 25 and np.all(up[-25:]))
    return dict(
        flights=flights,
        landed_hop=any(f["landed"] and f["ticks"] >= 2 and f["peak_m"] >= 0.01 for f in flights),
        stood_after_low=recovered,
        minimum_root_m=float(a[:, 2].min()),
        last_root_m=float(a[-1, 2]),
    )


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    cfg = settings()
    actor = load_actor(a.policy, student=not a.direct_teacher)
    sdk = ContactSDK(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    plan = read(a.plan)
    lib = {}
    refs = {}
    for row in plan["motions"]:
        path = Path(row["path"])
        key = row["key"]
        if digest(path) != row["sha256"]:
            raise ValueError("Changed motion " + key)
        item = joblib.load(path)
        if "reference" in item:
            refs[key] = item["reference"]
        else:
            lib[key] = item if "fps" in item else item[key]
    if lib:
        with tempfile.TemporaryDirectory() as work:
            refs.update(build_references(cfg, Path(work), lib))
    rows = []
    for row in plan["motions"]:
        key = row["key"]
        ref = refs[key]
        for damping in a.damping:
            sdk.kd = nominal if damping == "nominal" else nominal.clip(*clamp)
            for delay in a.delay_ms:
                sdk.observed = []
                sim = simulate(sdk, cfg, actor, ref, delay // 20)
                sim.pop("velocity_xy_m_s")
                rows.append(
                    dict(
                        clip=key,
                        split=row["split"],
                        family=row["family"],
                        damping=damping,
                        delay_ms=delay,
                        **sim,
                        **events(sdk.observed),
                        reference_low_m=float(ref["root_pos_w"][:, 2].min()),
                        reference_final_m=float(ref["root_pos_w"][-1, 2]),
                    )
                )
        print(key, rows[-1]["survival_s"], rows[-1]["landed_hop"], rows[-1]["stood_after_low"], flush=True)
        write(a.output.with_suffix(".partial.json"), rows)
    write(
        a.output, dict(policy=digest(a.policy), direct_teacher=a.direct_teacher, plan=digest(a.plan), cases=rows)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("policy", "output", "plan"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--delay-ms", type=int, nargs="+", choices=[0, 20, 40], default=[0, 20, 40])
    p.add_argument("--damping", nargs="+", choices=["sdk", "nominal"], default=["sdk", "nominal"])
    p.add_argument(
        "--direct-teacher", action="store_true", help="Evaluate a PM01 direct-reference teacher checkpoint"
    )
    run(p.parse_args())
