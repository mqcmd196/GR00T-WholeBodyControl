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
    actor = load_actor(args.policy, student=not direct_teacher)
    cfg = settings()
    sdk = SDKWalk(cfg)
    g = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [g.joint(i).name for i in range(1, g.njnt)]
    if args.mode == "planner":
        from pm01.planner import Planner, generate

        context = np.tile(g.qpos0, (4, 1))
        if args.csv:
            context = load_csv(args.csv, names)[0][[0, 2, 3, 5]]
        commands = args.command or [(10.0, 2.2, 0.0, 0.0)]
        trajectory = generate(Planner(args.planner), context, commands, args.seed)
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
    cases = []
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    for damping, kd in [("nominal", nominal), ("sdk", nominal.clip(*clamp))]:
        sdk.kd = kd
        for delay in (0, 20, 40):
            with torch.inference_mode():
                result = simulate(sdk, cfg, actor, ref, delay // 20)
            v = np.asarray(result.pop("velocity_xy_m_s"))
            result.update(mean_velocity_xy_m_s=v.mean(axis=0).tolist())
            if args.mode == "planner":
                run = np.array([np.cos(commands[-1][2]), np.sin(commands[-1][2])])
                window = v[150:450] @ run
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
            cases.append(dict(delay_ms=delay, damping=damping, **result))
    report = dict(
        mode=args.mode,
        clip=key,
        cases=cases,
        geometry=quality,
        controller="Direct-reference teacher" if direct_teacher else "SONIC",
        policy_sha256=digest(args.policy),
    )
    if args.mode == "planner":
        report.update(
            commands=commands,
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
    p.add_argument("--mode", choices=["robot", "smpl", "vr", "planner"], required=True)
    p.add_argument("--key")
    p.add_argument("--library", type=Path)
    p.add_argument("--smpl", type=Path)
    p.add_argument("--csv", type=Path)
    p.add_argument("--packet", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--planner", type=Path)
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
    if args.direct_teacher and args.mode not in ("robot", "planner"):
        p.error("--direct-teacher requires --mode robot or planner")
    os.environ["PM01_WORK"] = str(args.work.resolve())
    if args.sdk:
        os.environ["PM01_SDK"] = str(args.sdk.resolve())
    run(args)


if __name__ == "__main__":
    main()
