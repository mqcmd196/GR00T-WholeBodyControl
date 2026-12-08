"""Run a measured floor rise into a two-second standing hold on the same SDK robot."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.contact_skills import events
from pm01.direct_teacher_observations import root_trajectory_features
from pm01.evaluate import settings, simulate
from pm01.floor_start_probe import RestingFloorStart, load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

HOLD_TICKS = 100


def final_pose_hold(ref):
    """Preserve the original preview up to the boundary and then request a static pose."""
    n = len(ref["dof_pos"])
    result = {}
    for key, frames in ref.items():
        tail = np.repeat(frames[-1:], HOLD_TICKS, axis=0)
        if key in ("dof_vel", "body_lin_vel_w", "body_ang_vel_w"):
            tail.fill(0)
        elif key == "future":
            tail[:] = np.arange(n, n + HOLD_TICKS)[:, None]
        elif key == "root_features":
            horizon = ref["future"].shape[1]
            pos = torch.from_numpy(np.repeat(ref["root_pos_w"][-1:], horizon, axis=0))
            quat = torch.from_numpy(np.repeat(ref["root_quat_w"][-1:], horizon, axis=0))
            tail[:] = root_trajectory_features(pos[None], quat[None]).reshape(1, -1).numpy()
        result[key] = np.concatenate([frames, tail])
    return result


def remaining_reference(ref, start):
    """Start at a later reference frame while retaining its original velocities and preview."""
    if start < 0 or start >= len(ref["future"]):
        raise ValueError("Start frame outside the motion")
    remaining = {key: values[start:] for key, values in ref.items()}
    remaining["future"] = remaining["future"] - start
    return remaining


def strict_rise(sdk):
    return bool(
        sdk.initial_height < 0.45
        and (set.union(*sdk.early) - sdk.feet)
        and len(sdk.final_support) == 25
        and all(sdk.final_support)
        and events(sdk.observed)["stood_after_low"]
    )


class StandHandoff:
    def __init__(self, rise, stand, end):
        self.rise = rise
        self.stand = stand
        self.end = end
        self.source_recovered = False
        self.switch_tick = None
        self.hold_xy = None

    def at(self, obs, ref, t, data, sdk):
        if t == self.end:
            self.source_recovered = strict_rise(sdk)
            self.hold_xy = data.qpos[:2].copy()
            if self.source_recovered and self.stand is not None:
                self.switch_tick = t
        actor = self.rise if self.switch_tick is None else self.stand
        return actor(obs)


class StandingProbe(RestingFloorStart):
    def init(self, ref):
        self.support_history = []
        self.xy = []
        return super().init(ref)

    def errors(self, data, ref, t):
        errors = super().errors(data, ref, t)
        self.support_history.append(self.final_support[-1])
        self.xy.append(data.qpos[:2].copy())
        return errors


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cfg = settings()
    sdk = StandingProbe(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    general = load_actor(args.sonic)
    teacher = load_actor(args.teacher, student=False)
    actors = {"sonic": (general, None), "teacher": (teacher, None), "handoff": (teacher, general)}
    plan = [r for r in read(args.plan)["motions"] if r["split"] == args.split]
    if not plan or len({r["key"] for r in plan}) != len(plan):
        raise ValueError("Expected a nonempty panel with distinct recordings")
    refs = load_floor_references(cfg, plan)

    result = dict(
        sonic=digest(args.sonic),
        teacher=digest(args.teacher),
        plan=digest(args.plan),
        split=args.split,
        hold_ticks=HOLD_TICKS,
        cases=[],
    )
    frames = getattr(args, "start_frames", [0])
    if not frames or min(frames) < 0 or len(set(frames)) != len(frames):
        raise ValueError("Expected distinct nonnegative start frames")
    trials = [(r, start) for r in plan for start in frames if start < len(refs[r["key"]]["future"])]
    if not trials:
        raise ValueError("No recording contains any of the requested start frames")
    result["start_frames"] = frames
    for r, start in trials:
        original = remaining_reference(refs[r["key"]], start)
        boundary = len(original["future"])
        ref = final_pose_hold(original)
        for seed in args.seeds:
            sdk.seed = seed
            for damping in ("sdk", "nominal"):
                sdk.kd = nominal.clip(*clamp) if damping == "sdk" else nominal
                for ms in (0, 20, 40):
                    for name in args.controllers:
                        controller = StandHandoff(*actors[name], boundary)
                        outcome = simulate(sdk, cfg, controller, ref, ms // 20)
                        held = np.asarray(sdk.observed[boundary:]).reshape(-1, 4)
                        stable = (
                            (held[:, 2] > 0.65)
                            & (held[:, 3] > 0.85)
                            & np.asarray(sdk.support_history[boundary:], dtype=bool)
                        )
                        drift = None
                        if len(held):
                            drift = float(
                                np.linalg.norm(np.asarray(sdk.xy[boundary:]) - controller.hold_xy, axis=1).max()
                            )
                        success = bool(
                            outcome["completed"]
                            and controller.source_recovered
                            and len(held) == HOLD_TICKS
                            and stable.all()
                            and drift <= 0.20
                        )
                        peak = max(sum(v.values()) for v in sdk.early_loads) / sdk.weight_n
                        result["cases"].append(
                            dict(
                                clip=r["key"],
                                start_frame=start,
                                seed=seed,
                                damping=damping,
                                delay_ms=ms,
                                controller=name,
                                floor_start=bool(sdk.initial_height < 0.45 and (set.union(*sdk.early) - sdk.feet)),
                                early_peak_nonfoot_weight_fraction=peak,
                                source_ticks=boundary,
                                source_recovered=controller.source_recovered,
                                switch_tick=controller.switch_tick,
                                hold_ticks=len(held),
                                upright_feet_only_ticks=int(stable.sum()),
                                max_drift_m=drift,
                                strict_hold=success,
                                survival_s=outcome["survival_s"],
                                first_failure=outcome["first_failure"],
                            )
                        )
        write(args.output.with_suffix(".partial.json"), result)
    write(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "sonic", "teacher", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument(
        "--start-frames", type=int, nargs="+", default=[0],
        help="Replay the remaining recording from rest at each in-range 50 Hz frame",
    )
    parser.add_argument("--split", required=True, choices=("train", "validation"))
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=("sonic", "teacher", "handoff"),
        default=["sonic", "teacher", "handoff"],
    )
    args = parser.parse_args()
    if (
        min(args.seeds) < 0
        or len(set(args.seeds)) != len(args.seeds)
        or len(set(args.controllers)) != len(args.controllers)
    ):
        parser.error("Supply distinct nonnegative seeds and distinct controller names")
    run(args)
