"""Evaluate a recovery from a stationary, perturbed floor pose in the official EDU simulator."""

import argparse
from collections import deque
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.contact_skills import ContactSDK, events
from pm01.evaluate import build_references, settings, simulate
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


class RestingFloorStart(ContactSDK):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.feet = {self.m.body(f"LINK_FOOT_{side}").id for side in "LR"}
        self.weight_n = float(self.m.body_mass.sum() * abs(self.m.opt.gravity[2]))

    def floor_bodies(self, data):
        bodies = set()
        for contact in data.contact:
            if contact.dist <= 0 and self.floor in contact.geom:
                other = contact.geom2 if contact.geom1 == self.floor else contact.geom1
                bodies.add(int(self.m.geom_bodyid[other]))
        return bodies

    def nonfoot_load(self, data):
        """Measure the vertical component of each non-foot floor contact's normal force."""
        loads = {}
        wrench = np.empty(6)
        for i, contact in enumerate(data.contact):
            if contact.dist > 0 or self.floor not in contact.geom:
                continue
            other = contact.geom2 if contact.geom1 == self.floor else contact.geom1
            body = int(self.m.geom_bodyid[other])
            if body in self.feet:
                continue
            mujoco.mj_contactForce(self.m, data, i, wrench)
            vertical = max(0.0, wrench[0]) * abs(contact.frame[2])
            loads[body] = loads.get(body, 0.0) + vertical
        return loads

    def init(self, ref):
        data = super().init(ref)
        data.qvel[:] = 0
        if self.seed:
            rng = np.random.default_rng(self.seed)
            twist = Rotation.from_rotvec(np.r_[rng.normal(0, 0.012, 2), 0.0])
            base = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
            data.qpos[3:7] = (twist * base).as_quat(scalar_first=True)
            limits = self.m.jnt_range[self.m.dof_jntid[self.dq]]
            data.qpos[self.q] = np.clip(data.qpos[self.q] + rng.normal(0, 0.015, len(self.q)), *limits.T)
        mujoco.mj_forward(self.m, data)
        self.initial_height = float(data.xpos[self.base, 2])
        self.early = [self.floor_bodies(data)]
        self.early_loads = [self.nonfoot_load(data)]
        self.final_support = deque(maxlen=25)
        self.observed = []
        return data

    def errors(self, data, ref, t):
        bodies = self.floor_bodies(data)
        if t < 6:
            self.early.append(bodies)
            self.early_loads.append(self.nonfoot_load(data))
        self.final_support.append(bool(bodies) and bodies.issubset(self.feet))
        return super().errors(data, ref, t)


def load_floor_references(cfg, plan):
    packed, refs = {}, {}
    for row in plan:
        path = Path(row["path"])
        key = row["key"]
        if (
            digest(path) != row["sha256"]
            or row["family"] != "floor"
            or row["split"] not in ("train", "validation")
        ):
            raise ValueError(f"Expected a verified floor recovery training or validation reference: {key}")
        item = joblib.load(path)
        if "reference" in item:
            refs[key] = item["reference"]
        else:
            packed[key] = item if "fps" in item else item[key]
    if packed:
        with tempfile.TemporaryDirectory() as tmp:
            refs.update(build_references(cfg, Path(tmp), packed))
    return refs


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cfg = settings()
    actor = load_actor(args.policy, student=not args.direct_teacher)
    sdk = RestingFloorStart(cfg)
    reflect_left_knee = getattr(args, "reflect_left_knee", False)
    if reflect_left_knee:
        from pm01.floor_policy_reflection import KneeStartPolicy

        actor = KneeStartPolicy(actor, sdk)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    plan = read(args.plan)["motions"]
    refs = load_floor_references(cfg, plan)

    cases = []
    for row in plan:
        ref = refs[row["key"]]
        for damping in ("sdk", "nominal"):
            sdk.kd = nominal.clip(*clamp) if damping == "sdk" else nominal
            for delay in (0, 20, 40):
                for seed in args.seeds:
                    sdk.seed = seed
                    result = simulate(sdk, cfg, actor, ref, delay // 20)
                    outcome = events(sdk.observed)
                    early = set.union(*sdk.early) - sdk.feet
                    started_on_floor = sdk.initial_height < 0.45 and bool(early)
                    stable = len(sdk.final_support) == 25 and all(sdk.final_support)
                    peak = max(sdk.early_loads, key=lambda loads: sum(loads.values()))
                    cases.append(
                        dict(
                            clip=row["key"],
                            split=row["split"],
                            seed=seed,
                            damping=damping,
                            delay_ms=delay,
                            initial_height_m=sdk.initial_height,
                            early_nonfoot_contacts=sorted(sdk.m.body(i).name for i in early),
                            early_peak_nonfoot_weight_fraction=float(sum(peak.values()) / sdk.weight_n),
                            early_peak_nonfoot_load_n={sdk.m.body(i).name: float(v) for i, v in peak.items()},
                            floor_start=started_on_floor,
                            final_feet_only=stable,
                            completed=result["completed"],
                            survival_s=result["survival_s"],
                            first_failure=result["first_failure"],
                            stood_after_low=outcome["stood_after_low"],
                            recovered=bool(
                                started_on_floor and stable and result["completed"] and outcome["stood_after_low"]
                            ),
                            **(
                                dict(reflected=actor.reflected, support_tick=actor.support_tick)
                                if reflect_left_knee else {}
                            ),
                        )
                    )
        write(args.output.with_suffix(".partial.json"), cases)
    write(
        args.output,
        dict(
            plan=digest(args.plan),
            policy=digest(args.policy),
            direct_teacher=args.direct_teacher,
            stationary_initial_velocity=True,
            **(dict(reflect_left_knee=True) if reflect_left_knee else {}),
            cases=cases,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "policy", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--direct-teacher", action="store_true")
    parser.add_argument(
        "--reflect-left-knee", action="store_true", help="Evaluate policy reflection on left-knee starts"
    )
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="Zero uses the recorded pose at rest")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative reset seeds")
    run(args)
