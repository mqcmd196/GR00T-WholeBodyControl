"""Execute an explicit, stationary PM01 SDK get-up with four frozen policies at zero delay."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from pm01.eval_sdk_getup import StandCommand, evaluate, getup_observation
from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.sdk_getup_fallback import HORIZON, SUPPORT, decide
from pm01.sdk_getup_policy import Getup, sdk_action
from pm01.sdk_getup_preview import load_teacher
from pm01.sdk_getup_routing import state_id
from pm01.sdk_getup_validation import BOUNDARIES, check_decision, summarize

FORMAT = "pm01-sdk-stationary-getup-v1"


def pack(teachers, validation, output):
    """Keep just the actor tensors, in the exact order used for the validation comparison."""
    audit = read(validation / "audit.json")
    routes = read(validation / "routes.json")
    cases = read(validation / "cases.json")
    hashes = [read(folder / "selection.json")["sha256"] for folder in teachers]
    if (
        len(set(hashes)) != 4 or len(hashes) != 4 or hashes != routes["teachers"]
        or (routes["ticks"], routes["support"]) != (HORIZON, SUPPORT)
        or audit["routes"] != digest(validation / "routes.json")
        or audit["cases"] != digest(validation / "cases.json")
        or audit["independent_test_used"] or audit["split"] != "validation" or audit["delay_ms"] != 0
        or not audit["eligible"] or not audit["groups"]["knee"]["nominal"]["count"]
        or any(audit[k] != x for k, x in summarize(cases).items())
    ):
        raise ValueError("The supplied teachers did not pass the paired nominal SDK evaluation")
    for row, route in zip(cases, routes["routes"], strict=True):
        check_decision(route["decision"])
        if any(row[k] != v for k, v in route.items()) or route["decision"]["state"] != row["reset"]:
            raise ValueError("Mismatched validation plan")
    actors = [load_teacher(folder).actor.state_dict() for folder in teachers]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        p = Path(tmp) / "actors.pt"
        torch.save(dict(format=FORMAT, teachers=hashes, audit=digest(validation / "audit.json"),
                        actors=actors), p)
        load(p)
        p.rename(output)


def load(path):
    bundle = torch.load(path, weights_only=True, map_location="cpu")
    if (bundle["format"] != FORMAT or len(bundle["actors"]) != 4
            or len(bundle["teachers"]) != 4 or len(set(bundle["teachers"])) != 4):
        raise ValueError("Expected one primary and three distinct backup actors")
    nets = []
    for weights in bundle["actors"]:
        actor = Getup(weights["0.weight"].shape[1]).actor.eval().requires_grad_(False)
        actor.load_state_dict(weights)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise ValueError("Non-finite actor parameters")
        nets.append(SimpleNamespace(actor=actor))
    return nets


class GetupCommand:
    """Create once on the actual stationary SDK state. Call step once per 20 ms plant tick."""

    def __init__(self, sdk, data, actors):
        if (not np.isfinite(data.qpos).all() or np.any(data.qvel)
                or not 0 < data.xpos[sdk.base, 2] < 0.45):
            raise ValueError("Recovery requires a stationary low start")
        self.sdk = sdk
        self.data = data
        self.decision = decide(sdk, data, actors, "nominal")
        check_decision(self.decision)
        if self.decision["state"] != state_id(data):
            raise ValueError("Planning changed the physical start")
        self.actor = actors[self.decision["chosen"]].actor
        self.previous = np.zeros(24)
        self.start = data.time
        self.tick = 0

    @torch.inference_mode()
    def step(self):
        if abs(self.data.time - self.start - self.tick * 0.02) > 1e-7:
            raise ValueError("Skipped or repeated SDK control tick")
        x = getup_observation(self.sdk, self.data, self.previous, self.actor[0].in_features)
        self.previous = sdk_action(self.sdk, self.actor(torch.from_numpy(x)).numpy())
        self.tick += 1
        return self.previous.copy()


class Replay(StandCommand):
    """Only the evaluator sees the motion clock. The controller reads the SDK state."""

    def __init__(self, actors, end, native_end):
        super().__init__(None, end, native_end)
        self.actors = actors
        self.trace = []
        self.command = None

    def at(self, obs, ref, t, data, sdk):
        if t == 0:
            self.command = GetupCommand(sdk, data, self.actors)
        self.record_state(t, data, sdk)
        action = self.command.step()
        self.trace.append((data.qpos.copy(), action))
        return torch.from_numpy(action)


@torch.inference_mode()
def replay(sdk, cfg, actors, ref, seed, group):
    boundary = BOUNDARIES[group]
    controller = Replay(actors, boundary, len(ref["future"]))
    case = evaluate(sdk, cfg, None, ref, seed, boundary, controller=controller)
    decision = controller.command.decision
    if decision["state"] != case["reset"]:
        raise ValueError("Planner and replay starts differ")
    return decision, case, controller.trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("pack")
    build.add_argument("--teachers", type=Path, nargs=4, required=True)
    build.add_argument("--validation", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--panel", type=Path, required=True)
    run.add_argument("--key", required=True)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "pack":
        pack(args.teachers, args.validation, args.output)
        return
    rows = [r for r in read(args.panel)["motions"] if r["key"] == args.key]
    if len(rows) != 1 or rows[0]["split"] not in ("train", "validation"):
        raise ValueError("Expected one eligible floor motion")
    row = rows[0]
    group = "knee" if row["target_support"] == "knee" else "upper"
    cfg = settings()
    ref = load_floor_references(cfg, rows)[args.key]
    decision, case, trace = replay(robot(cfg), cfg, load(args.bundle), ref, args.seed, group)
    args.output.mkdir(exist_ok=False, parents=True)
    qpos, actions = map(np.stack, zip(*trace))
    trajectory = args.output / "trajectory.npz"
    np.savez_compressed(trajectory, qpos=qpos, actions=actions)
    write(args.output / "result.json", dict(
        key=args.key, split=row["split"], group=group, source=row["sha256"], decision=decision, case=case,
        bundle=digest(args.bundle), trajectory=digest(trajectory), fps=50, delay_ms=0,
    ))


if __name__ == "__main__":
    main()
