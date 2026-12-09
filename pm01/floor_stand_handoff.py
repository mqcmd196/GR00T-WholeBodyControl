"""Run a measured floor rise into a two-second standing hold on the same SDK robot."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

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
            if self.source_recovered and self.stand is not None and self.switch_tick is None:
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


def hold_metrics(sdk, controller, finished):
    boundary = controller.end
    window = slice(boundary, boundary + HOLD_TICKS)
    held = np.asarray(sdk.observed[window]).reshape(-1, 4)
    stable = (
        (held[:, 2] > 0.65)
        & (held[:, 3] > 0.85)
        & np.asarray(sdk.support_history[window], dtype=bool)
    )
    drift = None
    if len(held):
        drift = float(
            np.linalg.norm(np.asarray(sdk.xy[window]) - controller.hold_xy, axis=1).max()
        )
    success = bool(
        finished
        and controller.source_recovered
        and len(held) == HOLD_TICKS
        and stable.all()
        and drift <= 0.20
    )
    peak_loads = max(sdk.early_loads, key=lambda loads: sum(loads.values()))
    return dict(
        floor_start=bool(sdk.initial_height < 0.45 and (set.union(*sdk.early) - sdk.feet)),
        early_peak_nonfoot_weight_fraction=sum(peak_loads.values()) / sdk.weight_n,
        early_peak_nonfoot_load_n={sdk.m.body(i).name: float(v) for i, v in peak_loads.items()},
        source_ticks=boundary,
        source_recovered=controller.source_recovered,
        switch_tick=controller.switch_tick,
        hold_ticks=len(held),
        upright_feet_only_ticks=int(stable.sum()),
        max_drift_m=drift,
        strict_hold=success,
    )


def measure_hold(sdk, cfg, controller, ref, delay_ms):
    outcome = simulate(sdk, cfg, controller, ref, delay_ms // 20)
    return dict(**hold_metrics(sdk, controller, outcome["completed"]),
                survival_s=outcome["survival_s"], first_failure=outcome["first_failure"])


@torch.inference_mode()
def stationary_cases(cfg, refs, actors, seeds, frames, *, walking_bank=None):
    """Yield paired physical results for one reference and start frame at a time."""
    if not frames or min(frames) < 0 or len(set(frames)) != len(frames):
        raise ValueError("Expected distinct nonnegative start frames")
    sdk = StandingProbe(cfg)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    evaluated = False
    for key, source in refs.items():
        for start in frames:
            if start >= len(source["future"]):
                continue
            original = remaining_reference(source, start)
            boundary = len(original["future"])
            ref = final_pose_hold(original)
            walk = None
            if walking_bank is not None:
                from pm01.knee_walk import WalkAfterRise

                walk = WalkAfterRise(cfg, sdk.names, ref, walking_bank)
            cases = []
            for seed in seeds:
                sdk.seed = seed
                for damping in ("sdk", "nominal"):
                    sdk.kd = nominal.clip(*clamp) if damping == "sdk" else nominal
                    for ms in (0, 20, 40):
                        for name, models in actors.items():
                            controller = StandHandoff(*models, boundary)
                            if walk is None:
                                metrics = measure_hold(sdk, cfg, controller, ref, ms)
                            else:
                                metrics = walk.measure(sdk, cfg, controller, ms)
                            cases.append(dict(clip=key, start_frame=start, seed=seed, damping=damping,
                                              delay_ms=ms, controller=name, **metrics))
            evaluated = True
            yield cases
    if not evaluated:
        raise ValueError("No recording contains any of the requested start frames")


def export_command(output, panel, report, ordinary, rise):
    """Package the two measured SONIC checkpoints and their paired SDK results."""
    results = read(report)
    expected = dict(sonic=digest(ordinary), rise_sonic=digest(rise), plan=digest(panel), split="validation")
    if any(results.get(k) != v for k, v in expected.items()) or results["hold_ticks"] != HOLD_TICKS:
        raise ValueError("Command weights and validation panel must match the measured handover")
    subjects = {row["key"]: row.get("subject") for row in read(panel)["motions"] if row["split"] == "validation"}
    counts = {}
    successes = []
    for name in ("sonic", "student_handoff"):
        rows = [r for r in results["cases"] if r["controller"] == name]
        counts[name] = {(r["clip"], r["seed"], r["damping"], r["delay_ms"]): r["strict_hold"] for r in rows}
        if len(counts[name]) != len(rows) or any(r["start_frame"] != 0 for r in rows):
            raise ValueError("Expected distinct physical trials from the start of each reference")
        if name == "student_handoff":
            successes = [r for r in rows if r["strict_hold"]]
    ids = counts["sonic"].keys()
    seeds = {k[1] for k in ids}
    all_trials = {
        (clip, seed, drive, delay)
        for clip in subjects
        for seed in seeds
        for drive in ("nominal", "sdk")
        for delay in (0, 20, 40)
    }
    if not ids or ids != counts["student_handoff"].keys() or ids != all_trials:
        raise ValueError("Export requires complete paired validation trials")
    if (
        sum(counts["sonic"].values()) >= len(successes)
        or len({subjects[r["clip"]] for r in successes if subjects[r["clip"]]}) < 2
        or len({r["delay_ms"] for r in successes}) < 2
        or any(
            not r["floor_start"]
            or not r["source_recovered"]
            or r["switch_tick"] != r["source_ticks"]
            or r["upright_feet_only_ticks"] != HOLD_TICKS
            or r["hold_ticks"] != HOLD_TICKS
            or not 0 <= r["max_drift_m"] <= 0.20
            for r in successes
        )
    ):
        raise ValueError("The knee command did not establish a paired improvement across people and delays")
    files = {
        "standing.pt": expected["sonic"],
        "knee-rise.pt": expected["rise_sonic"],
        "validation.json": digest(report),
    }
    receipt = dict(
        mode="knee-rise",
        ordinary="standing.pt",
        rise="knee-rise.pt",
        files=files,
        panel_sha256=expected["plan"],
        conditions=len(ids),
        baseline_holds=sum(counts["sonic"].values()),
        command_holds=len(successes),
    )
    if output.exists():
        if (
            (output / "manifest.json").is_file()
            and read(output / "manifest.json") == receipt
            and all((output / k).is_file() and digest(output / k) == sha for k, sha in files.items())
        ):
            return
        raise FileExistsError(f"Output already contains a different bundle: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "command"
        bundle.mkdir()
        for source, name in ((ordinary, "standing.pt"), (rise, "knee-rise.pt"), (report, "validation.json")):
            shutil.copyfile(source, bundle / name)
            if digest(bundle / name) != files[name]:
                raise ValueError("Knee command inputs changed while packaging")
        write(bundle / "manifest.json", receipt)
        bundle.rename(output)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cfg = settings()
    general = load_actor(args.sonic)
    rise_sonic = getattr(args, "rise_sonic", None)
    if rise_sonic:
        rise = load_actor(rise_sonic)
        actors = {"sonic": (general, None), "student": (rise, None), "student_handoff": (rise, general)}
        weights = dict(rise_sonic=digest(rise_sonic))
    else:
        teacher = load_actor(args.teacher, student=False)
        actors = {"sonic": (general, None), "teacher": (teacher, None), "handoff": (teacher, general)}
        weights = dict(teacher=digest(args.teacher))
    selected = {name: actors[name] for name in (args.controllers or actors)}
    plan = [r for r in read(args.plan)["motions"] if r["split"] == args.split]
    if not plan or len({r["key"] for r in plan}) != len(plan):
        raise ValueError("Expected a nonempty panel with distinct recordings")
    refs = load_floor_references(cfg, plan)
    frames = getattr(args, "start_frames", [0])
    result = dict(sonic=digest(args.sonic), **weights, plan=digest(args.plan), split=args.split,
                  hold_ticks=HOLD_TICKS, cases=[], start_frames=frames)
    ordered = {r["key"]: refs[r["key"]] for r in plan}
    walking_bank = getattr(args, "walking_bank", None)
    if walking_bank:
        result["walking_bank_sha256"] = digest(walking_bank)
    for cases in stationary_cases(cfg, ordered, selected, args.seeds, frames, walking_bank=walking_bank):
        result["cases"].extend(cases)
        write(args.output.with_suffix(".partial.json"), result)
    write(args.output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "sonic", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher", type=Path)
    source.add_argument("--rise-sonic", type=Path, help="SONIC checkpoint for the rising phase")
    parser.add_argument(
        "--start-frames", type=int, nargs="+", default=[0],
        help="Replay the remaining recording from rest at each in-range 50 Hz frame",
    )
    parser.add_argument("--split", required=True, choices=("train", "validation"))
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=("sonic", "teacher", "handoff", "student", "student_handoff"),
    )
    parser.add_argument("--walking-bank", type=Path, help="Request forward walking after each successful two-second hold")
    parser.add_argument("--export-command", type=Path, help="Save the paired SONIC command and SDK validation")
    args = parser.parse_args()
    allowed = ("sonic", "student", "student_handoff") if args.rise_sonic else ("sonic", "teacher", "handoff")
    if args.controllers is None:
        args.controllers = list(allowed)
    elif not set(args.controllers) <= set(allowed):
        parser.error(f"Available controllers for this set of weights are {', '.join(allowed)}")
    if (
        min(args.seeds) < 0
        or len(set(args.seeds)) != len(args.seeds)
        or len(set(args.controllers)) != len(args.controllers)
    ):
        parser.error("Supply distinct nonnegative seeds and distinct controller names")
    if args.export_command and (not args.rise_sonic or args.split != "validation" or args.start_frames != [0]
                                or not {"sonic", "student_handoff"} <= set(args.controllers)):
        parser.error("--export-command requires a paired ordinary SONIC and student handover at validation frame zero")
    run(args)
    if args.export_command:
        export_command(args.export_command, args.plan, args.output, args.sonic, args.rise_sonic)
