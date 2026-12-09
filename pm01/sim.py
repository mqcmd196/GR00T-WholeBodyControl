"""Play robot, SMPL, virtual VR trackers or speed/direction commands in the official SDK simulator."""

import argparse
import os
from pathlib import Path
import tempfile
import joblib
import numpy as np
import torch


def run(args):
    from pm01.bones_retarget import G1_XML, Retargeter, load_csv
    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.modalities import ModeController, Replay, human_recording, load_actor, vr_from_g1
    from pm01.paths import DATA, SDK, digest, write
    from omegaconf import OmegaConf
    import mujoco

    torch.set_num_threads(args.threads)
    direct_teacher = getattr(args, "direct_teacher", False)
    if args.mode == "knee-rise":
        from pm01.floor_stand_handoff import stationary_cases

        cfg = settings()
        source = joblib.load(args.library, mmap_mode="r")
        if "fps" not in source and "reference" not in source:
            source = source[args.key]
        if "reference" in source:
            refs = {args.key: source["reference"]}
        else:
            with tempfile.TemporaryDirectory() as tmp:
                refs = build_references(cfg, Path(tmp), {args.key: source})
        actors = {"student_handoff": (load_actor(args.rise_policy), load_actor(args.policy))}
        bank = args.work / "references/walking.npz" if getattr(args, "walk_after_rise", False) else None
        cases = next(stationary_cases(cfg, refs, actors, [args.seed], [0], walking_bank=bank))
        write(args.output, dict(mode=args.mode, clip=args.key, policy_sha256=digest(args.policy),
                                rise_policy_sha256=digest(args.rise_policy), library_sha256=digest(args.library),
                                cases=cases, **({"walking_bank_sha256": digest(bank)} if bank else {})))
        if bank:
            print(f"Completed forward walking after the hold: {sum(r['walk_passed'] for r in cases)}/{len(cases)}")
        print(f"Knee rise and two-second standing hold: {sum(r['strict_hold'] for r in cases)}/{len(cases)}")
        return
    actor = load_actor(args.policy, student=not direct_teacher)
    cfg = settings()
    sdk = SDKWalk(cfg)
    g = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [g.joint(i).name for i in range(1, g.njnt)]
    packed_run = getattr(args, "run_reference", None)
    native = getattr(args, "native_gait", None) is not None or packed_run is not None
    steps = None
    entry_frames = 0
    stride = None
    turn = None
    if native:
        from pm01.native_run_command import generate as native_run

        commands = args.command or [(10.0, 2.2, 0.0, 0.0)]
        if len(commands) > 1 and packed_run and args.repeat_stride and args.course_calibration:
            from pm01.run_steering import parse_turn, turn_angles

            turn = parse_turn(commands)
        elif len(commands) != 1 or tuple(commands[0][1:]) != (2.2, 0.0, 0.0):
            raise ValueError(
                "Use a calibrated packed stride for a native turn, or a single forward 2.2 m/s command"
            )
        if packed_run:
            from pm01.native_run_command import load_reference

            duration = sum(c[0] for c in commands)
            if getattr(args, "repeat_stride", False):
                from pm01.run_stride import extend

                item, meta, _ = load_reference(packed_run, SDK, 9.0)
                item, stride = extend(item, duration)
                steps = int(round(duration * 50))
            else:
                item, meta, steps = load_reference(packed_run, SDK, duration)
            if getattr(args, "course_calibration", None):
                from pm01.run_course import calibrated

                item = calibrated(item, args.course_calibration, args.policy, packed_run)
            quality = meta["geometry"]
            if turn is not None:
                from pm01.multimotion_audit import MotionAudit
                from pm01.run_course import rotate_trajectory

                item = rotate_trajectory(item, turn_angles(len(item["dof"]), *turn))
                quality = MotionAudit().check(item)
                if not quality["accepted"]:
                    raise ValueError(f"Turn reference failed geometry checks: {quality}")
        else:
            item, quality, steps = native_run(
                SDK, args.native_gait, args.native_prior, args.seed, commands[0][0]
            )
        key = "native_run"
    elif args.mode == "planner":
        from pm01.planner import Planner, generate

        context = np.tile(g.qpos0, (4, 1))
        if args.csv:
            context = load_csv(args.csv, names)[0][[0, 2, 3, 5]]
        commands = args.command or [(10.0, 2.2, 0.0, 0.0)]
        trajectory = generate(Planner(args.planner), context, commands, args.seed, gait=getattr(args, "planner_gait", None), height=getattr(args, "planner_height", None))
        item, quality = Retargeter().convert(trajectory)
        key = "planned"
    else:
        if not args.key:
            raise ValueError("--key identifies the benchmark clip for reset and scoring")
        key = args.key
        item = joblib.load(args.library or DATA / "validation.pkl", mmap_mode="r")[key]
        quality = None
    with tempfile.TemporaryDirectory() as tmp:
        ref = build_references(cfg, Path(tmp), {key: item})[key]
    if getattr(args, "official_run_start", False):
        from pm01.evaluate import OfficialStand, stand_pose, with_standing_start

        sdk = OfficialStand(cfg, stand_pose(sdk.names))
        joined = with_standing_start(sdk, ref, cfg.manager_env.commands.motion.body_names)
        entry_frames = len(joined["future"]) - len(ref["future"])
        ref = joined
        steps += entry_frames
        physical_seed = getattr(args, "standing_perturbation_seed", None)
        if physical_seed is not None:
            from pm01.fast_command import VariedStandingStart

            sdk = VariedStandingStart(cfg, stand_pose(sdk.names))
            sdk.seed = physical_seed
    if args.mode in ("smpl", "vr"):
        if args.packet:
            with np.load(args.packet, allow_pickle=False) as src:
                packet = dict(src)
            if args.mode == "smpl" and "pose_aa" in packet:
                from pm01.modalities import smpl_axis_angle

                packet["local_joints"], packet["root_wxyz"] = smpl_axis_angle(packet["pose_aa"])
        elif args.mode == "smpl" and args.smpl:
            joint, quat = human_recording(args.smpl)
            packet = dict(local_joints=joint, root_wxyz=quat)
        elif args.mode == "vr" and args.csv:
            packet = vr_from_g1(load_csv(args.csv, names)[0], g)
        else:
            raise ValueError("Provide tracker packet NPZ, SMPL recording, or virtual VR source CSV")
        n = len(ref["dof_pos"])
        if n == 500 and len(packet["root_wxyz"]) >= n:
            packet = {k: v[:n] for k, v in packet.items()}
        elif abs(len(packet["root_wxyz"]) - n) > 2:
            raise ValueError("Input and scoring trajectory durations differ")
        control = ModeController(actor, args.mode)
        if args.adapter:
            weights = torch.load(args.adapter, map_location="cpu", weights_only=True)
            if weights["mode"] != args.mode or weights["controller"] != digest(args.policy):
                raise ValueError("Mode adapter belongs to a different policy or modality")
            control.load_adapter(weights)
        actor = Replay(control.eval(), args.mode, packet)
    if getattr(args, "track_course", False):
        from pm01.run_course import RunCourse

        actor = RunCourse(actor, entry_frames)
    cases = []
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    for damping, kd in [("nominal", nominal), ("sdk", nominal.clip(*clamp))]:
        sdk.kd = kd
        for delay in (0, 20, 40):
            with torch.inference_mode():
                added = max(0, 20 - delay) if native else 0
                result = simulate(
                    sdk,
                    cfg,
                    actor,
                    ref,
                    (delay + added) // 20,
                    steps=steps,
                    record_flight=native,
                    flight_start=entry_frames + 150,
                    record_root=native,
                    record_posture=args.mode == "planner",
                )
            if native:
                xy = np.asarray(result.pop("root_xy_m"))
                run_xy = xy[min(entry_frames, len(xy) - 1) :]
                result.update(
                    command_displacement_xy_m=(run_xy[-1] - run_xy[0]).tolist(),
                )
                if turn is None:
                    result["max_lateral_deviation_m"] = float(np.max(np.abs(run_xy[:, 1] - run_xy[0, 1])))
                result.update(added_buffer_ms=added, effective_delay_ms=delay + added)
            v = np.asarray(result.pop("velocity_xy_m_s"))
            result.update(mean_velocity_xy_m_s=v.mean(axis=0).tolist())
            if args.mode == "planner":
                facing_delta = result["final_mean_facing_rad"] - commands[-1][3]
                result["final_facing_error_deg"] = float(np.rad2deg(np.angle(np.exp(1j * facing_delta))))
                run = np.array([np.cos(commands[-1][2]), np.sin(commands[-1][2])])
                measured = v[entry_frames:]
                if turn is None:
                    forward = measured @ run
                else:
                    angles = turn_angles(len(measured), *turn)
                    forward = np.sum(measured * np.column_stack((np.cos(angles), np.sin(angles))), axis=1)
                    if result["completed"]:
                        vx, vy = measured[-100:].mean(axis=0)
                        result["final_two_seconds_heading_deg"] = float(np.degrees(np.arctan2(vy, vx)))
                window = forward[150:450]
                sustained = len(window) == 300
                result.update(
                    forward_median_3_9s=float(np.median(window)) if sustained else None,
                    forward_p10_3_9s=float(np.percentile(window, 10)) if sustained else None,
                    sustained_2mps=bool(
                        result["completed"]
                        and sustained
                        and np.median(window) >= 2
                        and np.percentile(window, 10) >= 1.7
                    ),
                )
            if native and result["completed"]:
                steady = forward[150:]
                result.update(
                    post_acceleration_median_mps=float(np.median(steady)),
                    post_acceleration_p10_mps=float(np.quantile(steady, 0.1)),
                    final_two_seconds_mean_mps=float(forward[-100:].mean()),
                )
            cases.append(dict(delay_ms=delay, damping=damping, **result))
    report = dict(
        mode=args.mode,
        clip=key,
        cases=cases,
        geometry=quality,
        controller="Direct-reference teacher" if direct_teacher else "SONIC",
        policy_sha256=digest(args.policy),
    )
    if native:
        report.update(
            standing_perturbation_seed=getattr(args, "standing_perturbation_seed", None),
            course_calibration_sha256=(
                digest(args.course_calibration)
                if getattr(args, "course_calibration", None)
                else None
            ),
            track_course=getattr(args, "track_course", False),
            repeated_stride=stride,
            native_reference_prior_sha256=(
                meta["prior_sha256"] if packed_run else digest(args.native_prior)
            ),
            packed_reference_sha256=digest(packed_run) if packed_run else None,
            native_reference_seed=meta["reference_seed"] if packed_run else args.seed,
            native_reference_delay_ms=20,
            entry_frames=entry_frames,
            running_seconds=steps / 50 - entry_frames / 50,
            start="official_stand" if entry_frames else "reference_pose",
        )
    if args.mode == "planner":
        report.update(
            commands=commands,
            planner_gait=getattr(args, "planner_gait", None),
            planner_height=getattr(args, "planner_height", None),
            reference_horizontal_median_m_s=float(
                np.median(
                    np.linalg.norm(np.diff(item["root_trans_offset"][:, :2], axis=0) * 50, axis=1)
                )
            ),
        )
    write(args.output, report)
    print(
        f"{args.mode}: {sum(r['completed'] for r in cases)}/{len(cases)} completed; {args.output}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument(
        "--direct-teacher", action="store_true",
        help="Evaluate a direct-reference teacher in robot or planner mode",
    )
    p.add_argument("--mode", choices=["robot", "smpl", "vr", "planner", "knee-rise"], required=True)
    p.add_argument("--walk-after-rise", action="store_true", help="Request three seconds of forward walking after the measured standing hold")
    p.add_argument("--rise-policy", type=Path, help="SONIC checkpoint for a knee-rise command")
    p.add_argument("--key")
    p.add_argument("--library", type=Path)
    p.add_argument("--smpl", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument("--packet", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--planner", type=Path)
    p.add_argument("--planner-gait", choices=("idle", "slow_walk", "walk", "run", "squat", "kneel_both", "kneel", "crawl"))
    p.add_argument("--planner-height", type=float, help="G1 planner height in metres for squat, kneel or crawl")
    p.add_argument(
        "--course-calibration", type=Path, help="Align a packed run to the measured forward course"
    )
    p.add_argument(
        "--track-course", action="store_true", help="Correct running heading from lateral drift"
    )
    p.add_argument(
        "--repeat-stride",
        action="store_true",
        help="Extend a packed straight run with a matched steady stride",
    )
    p.add_argument(
        "--run-reference",
        type=Path,
        help="Play a precomputed native forward run without loading a gait teacher",
    )
    p.add_argument(
        "--causal-commands",
        action="store_true",
        help="Switch speed and course on arrival, retaining simulated state and planning from the active command",
    )
    p.add_argument(
        "--slowdown-calibration",
        type=Path,
        help="Training slowdown report for causal commands on a different package",
    )
    p.add_argument("--native-gait", type=Path, help="Use the native PM01 forward running reference")
    p.add_argument("--native-prior", type=Path, help="Trained speed prior for --native-gait")
    p.add_argument(
        "--standing-perturbation-seed",
        type=int,
        help="Perturb the simulated physical standing pose before running",
    )
    p.add_argument(
        "--official-run-start",
        action="store_true",
        help="Include 2 s in official standing posture and a 1 s handover before running",
    )
    p.add_argument(
        "--command",
        action="append",
        nargs=4,
        type=float,
        metavar=("SECONDS", "SPEED", "HEADING_RAD", "FACING_RAD"),
    )
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.walk_after_rise and args.mode != "knee-rise":
        p.error("--walk-after-rise applies to knee-rise mode")
    if bool(args.rise_policy) != (args.mode == "knee-rise"):
        p.error("--rise-policy is required in knee-rise mode")
    if args.mode == "knee-rise" and (not args.key or not args.library):
        p.error("Knee-rise mode requires a reference key and library")

    if (args.planner_gait or args.planner_height is not None) and (args.mode != "planner" or args.native_gait or args.run_reference):
        p.error("Planner gait and height apply to the released planner in planner mode")
    if bool(args.native_gait) != bool(args.native_prior):
        p.error("--native-gait and --native-prior are used together")
    if args.course_calibration and (not args.run_reference or args.track_course):
        p.error("Course calibration requires a packed reference and disables dynamic steering")
    if args.track_course and not (args.native_gait or args.run_reference):
        p.error("--track-course requires a native running reference")
    if args.repeat_stride and not args.run_reference:
        p.error("--repeat-stride requires --run-reference")
    if args.run_reference and args.native_gait:
        p.error("Choose a packed running reference or a generator")
    if (args.native_gait or args.run_reference) and (
        args.mode != "planner" or args.direct_teacher or args.planner or args.csv
    ):
        p.error(
            "Native running requires SONIC planner mode with the native gait as its only source"
        )
    if args.standing_perturbation_seed is not None and not args.official_run_start:
        p.error("--standing-perturbation-seed requires --official-run-start")
    if args.official_run_start and not (args.native_gait or args.run_reference):
        p.error("--official-run-start requires a native running reference")
    if args.direct_teacher and args.mode not in ("robot", "planner"):
        p.error("--direct-teacher requires --mode robot or planner")
    os.environ["PM01_WORK"] = str(args.work.resolve())
    if args.sdk:
        os.environ["PM01_SDK"] = str(args.sdk.resolve())
    if args.slowdown_calibration and not args.causal_commands:
        p.error("--slowdown-calibration requires --causal-commands")
    if args.causal_commands:
        if not (args.repeat_stride and args.course_calibration and args.official_run_start and args.command):
            p.error("Causal commands require a calibrated repeated stride, --official-run-start and --command")
        if any(not np.isclose(heading, facing) for _, _, heading, facing in args.command):
            p.error("A running command requires the facing direction to follow its course")
        from pm01.run_command_series import run as run_series

        run_series(
            argparse.Namespace(
                policy=args.policy,
                reference=args.run_reference,
                calibration=args.course_calibration,
                command=[(duration, speed, np.degrees(heading)) for duration, speed, heading, _ in args.command],
                seed=args.standing_perturbation_seed,
                output=args.output,
                fixed_turn_time=False,
                compensate_delay=False,
                bank_turn=True,
                slowdown_calibration=args.slowdown_calibration,
            )
        )
        return
    run(args)


if __name__ == "__main__":
    main()
