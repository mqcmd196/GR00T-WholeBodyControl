"""Interactive speed and heading commands in MuJoCo using the released kinematic planner."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import torch


def play(a):
    import mujoco
    from pm01.bones_retarget import Retargeter
    from pm01.evaluate import SDKWalk, OfficialStand, build_references, settings, stand_pose
    from pm01.modalities import load_actor
    from pm01.paths import write
    from pm01.planner import Planner, generate
    from pm01.plant import standing_reference, advance

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    plant = OfficialStand(cfg, stand_pose(sdk.names))
    data = plant.init(standing_reference(sdk))
    actor = load_actor(a.policy)
    planner = Planner(a.planner)
    retarget = Retargeter()
    context = np.tile(retarget.g.qpos0, (4, 1))
    # Begin in the official static stance, with a matching upright reference.
    ref = standing_reference(sdk)
    ref["dof_pos"][0] = data.qpos[sdk.q]
    ref["root_pos_w"][0] = data.qpos[:3]
    ref["root_quat_w"][0] = data.qpos[3:7]
    desired = [0.0, 0.0]
    stop = False

    def keyboard(code):
        nonlocal stop
        if code in (ord("W"), ord("S")):
            desired[0] = float(np.clip(desired[0] + (0.2 if code == ord("W") else -0.2), 0, 3))
        if code in (ord("A"), ord("D")):
            desired[1] += 0.15 if code == ord("A") else -0.15
        if code == 32:
            desired[0] = 0.0
        if code == ord("Q"):
            stop = True

    script = []
    if a.commands:
        script = json.loads(a.commands.read_text())
        if any(len(e) != 3 or not np.isfinite(e).all() or e[0] < 0 or e[1] < 0 for e in script):
            raise ValueError("Expected ordered [time_s, speed_m_s, heading_rad] commands")
        if [e[0] for e in script] != sorted(e[0] for e in script):
            raise ValueError("Commands out of order")
    segment = None
    hist = [deque(maxlen=10) for _ in range(5)]
    fifo = deque(data.qpos[sdk.q].copy() for _ in range(a.delay_ms // 20))
    prev = np.zeros(24)
    rows = []
    replans = []
    previous = None
    cursor = 0
    with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
        viewer = None
        pad = None
        if a.input != "script" or a.viewer:
            import mujoco.viewer

            viewer = stack.enter_context(
                mujoco.viewer.launch_passive(sdk.m, data, key_callback=keyboard)
            )
        if a.input == "gamepad":
            import pygame

            pygame.init()
            stack.callback(pygame.quit)
            if pygame.joystick.get_count() == 0:
                raise RuntimeError("No gamepad available")
            pad = pygame.joystick.Joystick(0)
            pad.init()
        for tick in range(round(50 * a.seconds)):
            start = time.monotonic()
            if viewer and not viewer.is_running() or stop:
                break
            if pad:
                pygame.event.pump()
                desired[:] = [
                    round(max(0.0, -pad.get_axis(1)) * 3, 1),
                    round(-pad.get_axis(0) * np.pi, 1),
                ]
            while script and script[0][0] <= tick * 0.02:
                _, *command = script.pop(0)
                desired[:] = command
            moved = previous != tuple(desired)
            if moved or (previous[0] > 0 and cursor >= 40):
                speed, heading = desired
                if segment is not None:
                    latest = min(max(0, cursor - 1), len(segment) - 1)
                    context = segment[np.maximum(0, latest + np.array([-5, -3, -2, 0]))].copy()
                segment = generate(
                    planner, context, [(1.4, speed, heading, heading)], a.seed + len(replans)
                )
                motion, report = retarget.convert(segment)
                # Store the next horizon in the same world frame as the current plant.
                motion["root_trans_offset"][:, :2] += (
                    data.qpos[:2] - motion["root_trans_offset"][0, :2]
                )
                origin = build_references(cfg, Path(tmp), {"plan": motion})["plan"]
                ref = origin
                cursor = 0
                previous = tuple(desired)
                replans.append(
                    dict(
                        frame=tick,
                        speed=speed,
                        heading=heading,
                        geometry_accepted=report["accepted"],
                    )
                )
            obs = sdk.observations(data, ref, min(cursor, len(ref["dof_pos"]) - 1), prev, hist)
            with torch.inference_mode():
                prev = actor(obs).numpy().reshape(24).clip(-20, 20)
            advance(sdk, data, prev, fifo)
            cursor += 1
            rows.append(
                dict(
                    tick=tick,
                    command=desired.copy(),
                    root=data.qpos[:3].tolist(),
                    velocity=data.qvel[:2].tolist(),
                )
            )
            if viewer:
                viewer.sync()
                time.sleep(max(0.0, 0.02 - (time.monotonic() - start)))
            if data.qpos[2] < 0.45 or data.xmat[sdk.base, 8] < 0.5:
                break
    write(
        a.output,
        dict(
            rows=rows,
            replans=replans,
            seconds=len(rows) * 0.02,
            fallen=bool(data.qpos[2] < 0.45 or data.xmat[sdk.base, 8] < 0.5),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--sdk", type=Path)
    p.add_argument("--policy", required=True, type=Path)
    p.add_argument("--planner", type=Path)
    p.add_argument("--input", choices=("keyboard", "gamepad", "script"), default="keyboard")
    p.add_argument("--commands", type=Path)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--delay-ms", type=int, choices=[0, 20, 40], default=0)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.input == "script" and not a.commands:
        p.error("--input script needs --commands")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    if a.sdk:
        os.environ["PM01_SDK"] = str(a.sdk.resolve())
    play(a)


if __name__ == "__main__":
    main()
