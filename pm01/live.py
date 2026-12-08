"""Step a serial-SDK PM01 at 50 Hz using SMPL or headset/controller input on stdin."""

import argparse
from collections import deque
from contextlib import nullcontext, ExitStack
import time
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch


def play(args, output, lines=None):
    from pm01.evaluate import SDKWalk, OfficialStand, settings, stand_pose
    from pm01.modalities import ModeController, load_actor, smpl_features, vr_features
    from pm01.paths import digest
    from pm01.plant import standing_reference, advance

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    stand = OfficialStand(cfg, stand_pose(sdk.names))
    ref = standing_reference(sdk)
    d = stand.init(ref)
    robot = load_actor(args.policy)
    tracker_fit = None
    if getattr(args, "tracker_reference", None):
        from pm01.headset_reference import OFFSETS, buffered_packets as buffer_trackers, load

        tracker_fit = load(args.tracker_reference)
        if getattr(args, "three_point_fallback", None):
            from pm01.headset_reference import AnkleFallback

            tracker_fit = AnkleFallback(tracker_fit, load(args.three_point_fallback)).eval()
    actor = None if tracker_fit is not None else ModeController(robot, args.mode).eval()
    if args.adapter:
        ck = torch.load(args.adapter, map_location="cpu", weights_only=True)
        if ck["mode"] != args.mode or ck["controller"] != digest(args.policy):
            raise ValueError("Adapter was trained for a different controller")
        actor.load_adapter(ck)
    from pm01.vr_legs import HeadsetControl
    from pm01.planner import Planner

    calibration = (
        HeadsetControl(Planner(args.planner) if args.legs == "planner" else None)
        if args.mode == "vr"
        else None
    )
    from pm01.headset import HeadsetStream

    from pm01.hand_position import HandPosition

    hand_position = (
        HandPosition(sdk, args.tracker_scale)
        if getattr(args, "hands", "learned") == "position"
        else None
    )
    tracked = HeadsetStream(args.tracker_scale) if args.mode == "headset" else None
    history = [deque(maxlen=10) for _ in range(5)]
    fifo = deque([d.qpos[sdk.q].copy() for _ in range(args.delay_ms // 20)])
    previous = np.zeros(24)
    seq = -1
    if args.viewer:
        from mujoco import viewer

        display = viewer.launch_passive(sdk.m, d)
    else:
        display = nullcontext(None)
    with ExitStack() as resources:
        window = resources.enter_context(display)
        locomotion = None
        if args.mode == "headset" and args.legs == "planner":
            from pm01.planner import PlannedReference, BufferedReference
            from pm01.headset import TO_ROBOT, RestingHands

            locomotion = PlannedReference(Planner(args.planner), cfg, 71)
            if args.realtime:
                locomotion = BufferedReference(locomotion, d.qpos[:2])
                resources.callback(locomotion.close)
            upper = [
                i
                for i, name in enumerate(sdk.names)
                if "SHOULDER" in name or "ELBOW" in name or "HEAD" in name
            ]
            resting = RestingHands(args.tracker_scale)
            head_history = deque(maxlen=11)
            command = (0.0, 0.0)

        start_time = None
        previous_smpl = None
        packets = map(json.loads, sys.stdin if lines is None else lines)
        buffered_smpl = args.mode == "smpl" and args.smpl_preview == "buffered"
        if buffered_smpl:
            from pm01.smpl_stream import buffered_packets

            predictor = None
            if getattr(args, "pico_forecast", None):
                from pm01.pico_forecast import AdaptivePoseForecast, PoseForecast

                predictor_type = AdaptivePoseForecast if getattr(args, "pico_adaptive", False) else PoseForecast
                predictor = predictor_type(args.pico_forecast)
            packets = buffered_packets(
                packets,
                getattr(args, "smpl_lookahead", 9),
                forecast=getattr(args, "smpl_forecast", False),
                pose_forecast=predictor,
            )
        if tracker_fit is not None:
            packets = buffer_trackers(
                packets,
                args.tracker_scale,
                hold_planted=getattr(args, "hold_planted_ankle", False),
                allow_ankle_disconnect=getattr(args, "allow_ankle_disconnect", False),
                ankles=getattr(tracker_fit, "ankles", False),
                offsets=getattr(tracker_fit, "offsets", OFFSETS),
            )
        for packet in packets:
            if args.realtime:
                if start_time is None:
                    start_time = time.perf_counter()
                time.sleep(max(0.0, start_time + (seq + 1) * 0.02 - time.perf_counter()))
            started = time.perf_counter()
            if window and not window.is_running():
                break
            if packet["frame"] != seq + 1:
                raise ValueError("Missing or out-of-order 50 Hz input frame")
            seq = packet["frame"]
            base = d.xquat[sdk.base].copy()
            if tracker_fit is not None:
                x = packet["tracker_features"]
            elif args.mode == "headset":
                x = tracked.packet(packet["openxr_position"], packet["openxr_xyzw"])
            elif args.mode == "vr":
                if "openxr_position" in packet:
                    calibrated = calibration.packet(
                        packet["openxr_position"], packet["openxr_xyzw"], base
                    )
                    packet = {**calibrated, **packet}
                x = vr_features(
                    packet["position"],
                    packet["rotation"],
                    packet["root_wxyz"],
                    base,
                    packet["lower_q"],
                    packet["lower_dq"],
                )
            elif "pose_aa" in packet:
                from pm01.modalities import smpl_axis_angle

                pose = np.asarray(packet["pose_aa"])
                if pose.shape in ((72,), (24, 3)):
                    from pm01.smpl_stream import preview

                    measured = pose.reshape(1, 72)
                    pose = preview(
                        measured,
                        measured if previous_smpl is None else previous_smpl,
                        args.smpl_preview,
                    )[0]
                    previous_smpl = measured
                else:
                    previous_smpl = pose.reshape(-1, 72)[:1]
                joints, quat = smpl_axis_angle(pose)
                x = smpl_features(joints, quat, base, packet.get("wrist"))
            else:
                x = smpl_features(
                    packet["local_joints"], packet["root_wxyz"], base, packet.get("wrist")
                )
            index = 0
            if locomotion:
                head_history.append(
                    TO_ROBOT.apply(packet["openxr_position"][2]) * args.tracker_scale
                )
                if len(head_history) == 11 and seq % 10 == 0:
                    v = (head_history[-1] - head_history[0])[:2] * 5
                    speed = float(np.linalg.norm(v))
                    heading = float(np.arctan2(v[1], v[0]))
                    heading_change = abs(np.angle(np.exp(1j * (heading - command[1]))))
                    if speed < 0.15:
                        command = (0.0, 0.0)
                    elif abs(speed - command[0]) > 0.10 or heading_change > 0.12:
                        command = (min(speed, 3.0), heading)
                rest = resting.packet(packet["openxr_position"], packet["openxr_xyzw"])
                ref, index = locomotion.next(seq, command, d.qpos[:2])
            obs = sdk.observations(d, ref, index, previous, history)
            with torch.inference_mode():
                tensor = torch.from_numpy(x)[None]
                if tracker_fit is None:
                    output_action = actor(tensor, obs["actor_obs"])
                else:
                    output_action = tracker_fit.command(
                        tracker_fit(tensor), packet["tracker_yaw"], base, obs["actor_obs"], robot
                    )
                previous = output_action.numpy().reshape(24).clip(-20, 20)
                if locomotion:
                    # The reference controller handles balance and travel. The tracker supplies arms and neck.
                    planned = actor.actor(obs).numpy().reshape(24).clip(-20, 20)
                    if command[0] > 0:
                        reference = (
                            actor(torch.from_numpy(rest)[None], obs["actor_obs"])
                            .numpy()
                            .reshape(24)
                        )
                        planned[upper] = np.clip(
                            planned[upper] + previous[upper] - reference[upper], -20, 20
                        )
                    else:
                        planned[upper] = previous[upper]
                    if hand_position:
                        planned = hand_position.command(
                            d, planned, packet["openxr_position"], packet["openxr_xyzw"]
                        )
                    previous = planned
            advance(sdk, d, previous, fifo)
            if window:
                window.sync()
            upright = d.xmat[sdk.base, 8]
            fallen = bool(d.qpos[2] < 0.45 or upright < 0.5)
            print(
                json.dumps(
                    dict(
                        frame=seq,
                        **(
                            {"latest_input_frame": packet["latest_input_frame"]}
                            if buffered_smpl or tracker_fit is not None
                            else {}
                        ),
                        sim_time_s=d.time,
                        wall_time_s=(
                            (time.perf_counter() - start_time) if start_time is not None else None
                        ),
                        processing_ms=1000 * (time.perf_counter() - started),
                        root_xyz=d.qpos[:3].tolist(),
                        q=d.qpos[sdk.q].tolist(),
                        fallen=fallen,
                    ),
                    allow_nan=False,
                ),
                file=output,
                flush=True,
            )
            if fallen:
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--pico-adaptive", action="store_true", help="Weight short PICO forecasts using observed errors")
    p.add_argument("--pico-forecast", type=Path, help="Fitted local-joint predictor for a 60 ms PICO SIM buffer")
    p.add_argument("--smpl-forecast", action="store_true", help="Extrapolate unobserved SMPL frames from measured motion")
    p.add_argument("--smpl-lookahead", type=int, choices=range(10), default=9, help="Future frames in buffered SMPL mode at 50 Hz")
    p.add_argument("--sdk", type=Path)
    p.add_argument(
        "--realtime",
        action="store_true",
        help="Pace the 50 Hz simulator and compute locomotion horizons in a worker",
    )
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--mode", choices=["smpl", "vr", "headset"], required=True)
    p.add_argument(
        "--tracker-scale",
        type=float,
        default=1.0,
        help="Tracking-space scale for the learned headset input",
    )
    p.add_argument(
        "--smpl-preview",
        choices=("hold", "predict", "buffered"),
        default="predict",
        help="Build the 10-frame horizon from single poses; buffered waits for the specified lookahead at 50 Hz",
    )
    p.add_argument("--adapter", type=Path)
    p.add_argument(
        "--allow-ankle-disconnect",
        action="store_true",
        help="Accept compact packets on ankle disconnect; ankle_valid identifies a single tracked ankle",
    )
    p.add_argument(
        "--three-point-fallback",
        type=Path,
        help="Use matched head-and-hands weights when both ankle signals are missing",
    )
    p.add_argument(
        "--tracker-reference",
        type=Path,
        help="Infer robot references from three or five trackers using the buffer specified by the checkpoint",
    )
    p.add_argument("--viewer", action="store_true", help="Show the live simulated PM01 in MuJoCo")
    p.add_argument(
        "--hands",
        choices=("learned", "position"),
        default="learned",
        help="Track relative hand positions with five-DoF arm IK during planned locomotion",
    )
    p.add_argument("--legs", choices=("neutral", "planner"), default="neutral")
    p.add_argument("--planner", type=Path, help="Optional local pinned planner ONNX")
    p.add_argument("--delay-ms", type=int, choices=[0, 20, 40], default=0)
    p.add_argument(
        "--hold-planted-ankle",
        action="store_true",
        help="Use the last measured world pose during a short stationary-ankle outage",
    )
    a = p.parse_args()
    if (a.allow_ankle_disconnect or a.three_point_fallback) and not a.tracker_reference:
        p.error("Ankle availability options require a five-point tracker reference")
    if a.hold_planted_ankle and not a.tracker_reference:
        p.error("--hold-planted-ankle requires a five-point tracker adapter")
    if a.tracker_reference and (
        a.mode != "headset" or a.legs != "neutral" or a.adapter or a.hands != "learned"
    ):
        p.error(
            "--tracker-reference requires standalone headset input with learned hands and no separate adapter"
        )
    if a.pico_adaptive and not a.pico_forecast:
        p.error("--pico-adaptive requires --pico-forecast")
    if a.pico_forecast and (a.mode != "smpl" or a.smpl_preview != "buffered" or a.smpl_lookahead != 3):
        p.error("--pico-forecast needs buffered SMPL with three frames of measured preview")
    if a.smpl_forecast and (a.mode != "smpl" or a.smpl_preview != "buffered" or a.smpl_lookahead not in range(1, 9)):
        p.error("--smpl-forecast needs buffered SMPL and 1 through 8 frames of measured preview")
    if a.smpl_preview == "buffered" and a.mode != "smpl":
        p.error("--smpl-preview buffered requires --mode smpl")
    if a.hands == "position" and (a.mode != "headset" or a.legs != "planner"):
        p.error("--hands position requires --mode headset --legs planner")
    if a.mode == "headset" and not (a.adapter or a.tracker_reference):
        p.error("--mode headset requires --adapter or --tracker-reference")
    if not np.isfinite(a.tracker_scale) or a.tracker_scale <= 0:
        p.error("--tracker-scale must be positive and finite")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    if a.sdk:
        os.environ["PM01_SDK"] = str(a.sdk.resolve())
    # Native simulation/BLAS libraries can print on fd 1, including at shutdown.
    # Reserve the caller's stdout for machine-readable frames throughout the process.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as output:
        sys.stdout.flush()
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        play(a, output)


if __name__ == "__main__":
    main()
