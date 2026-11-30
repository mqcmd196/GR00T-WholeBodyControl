"""Interactive speed and heading commands in MuJoCo using the released kinematic planner."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
import numpy as np
import torch


def play(a):
    import mujoco
    from pm01.evaluate import SDKWalk, OfficialStand, settings, stand_pose
    from pm01.modalities import load_actor
    from pm01.paths import write
    from pm01.planner import Planner, PlannedReference, BufferedReference
    from pm01.plant import standing_reference, advance

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    plant = OfficialStand(cfg, stand_pose(sdk.names))
    data = plant.init(standing_reference(sdk))
    actor = load_actor(a.policy)
    planner = Planner(a.planner)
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
    hist = [deque(maxlen=10) for _ in range(5)]
    fifo = deque(data.qpos[sdk.q].copy() for _ in range(a.delay_ms // 20))
    prev = np.zeros(24)
    rows = []
    with ExitStack() as stack:
        path = PlannedReference(planner, cfg, a.seed)
        paced = a.input != "script" or a.viewer or a.realtime
        if paced:
            path = BufferedReference(path, data.qpos[:2])
            stack.callback(path.close)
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
            ref, index = path.next(tick, desired, data.qpos[:2])
            obs = sdk.observations(data, ref, index, prev, hist)
            with torch.inference_mode():
                prev = actor(obs).numpy().reshape(24).clip(-20, 20)
            advance(sdk, data, prev, fifo)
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
            if paced:
                time.sleep(max(0.0, 0.02 - (time.monotonic() - start)))
            if data.qpos[2] < 0.45 or data.xmat[sdk.base, 8] < 0.5:
                break
    write(
        a.output,
        dict(
            rows=rows,
            replans=path.replans,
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
    p.add_argument(
        "--realtime",
        action="store_true",
        help="Run scripted commands on the live, buffered wall-clock path",
    )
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
