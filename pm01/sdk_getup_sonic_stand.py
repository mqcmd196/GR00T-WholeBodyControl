"""Evaluate a simulated handoff from a floor teacher to a frozen SONIC standing command."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from pm01.eval_sdk_getup import StandCommand, evaluate
from pm01.evaluate import SDKWalk, rot, settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.plant import advance, standing_reference
from pm01.prepare_sdk_getup import robot
from pm01.sdk_getup_preview import load_teacher

UPRIGHT_TICKS = 5
BLEND_TICKS = 10


class RecordedRise(StandCommand):
    def __init__(self, net, end, native_end):
        super().__init__(net, end, native_end)
        self.actions = []

    def at(self, obs, ref, t, data, sdk):
        action = super().at(obs, ref, t, data, sdk)
        self.actions.append(action.numpy().copy())
        return action


class SonicStandingCommand(RecordedRise):
    def __init__(self, net, end, native_end, sonic, sdk):
        super().__init__(net, end, native_end)
        self.sonic = sonic
        self.standing = standing_reference(sdk)
        self.streak = 0
        self.transition = None
        self.standing_ticks = 0
        self.max_target_step_rad = 0.0
        self.first_support_loss = None

    def at(self, obs, ref, t, data, sdk):
        upright = bool(
            sdk.final_support
            and sdk.final_support[-1]
            and data.xpos[sdk.base, 2] > 0.65
            and data.xmat[sdk.base, 8] > 0.85
        )
        if self.transition is None:
            self.streak = self.streak + 1 if upright else 0
            if self.streak < UPRIGHT_TICKS:
                return super().at(obs, ref, t, data, sdk)
            matrix = data.xmat[sdk.base]
            yaw = float(np.arctan2(matrix[3], matrix[0]))
            self.standing["root_quat_w"][0] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.transition = dict(
                tick=t,
                height_m=float(data.xpos[sdk.base, 2]),
                up=float(matrix[8]),
                yaw_rad=yaw,
                speed_xy_m_s=float(np.linalg.norm(data.qvel[:2])),
            )
            self.last_rise = self.previous.copy()

        elif not upright and self.first_support_loss is None:
            self.first_support_loss = dict(
                tick=t,
                up=float(data.xmat[sdk.base, 8]),
                height_m=float(data.xpos[sdk.base, 2]),
                feet_only=bool(sdk.final_support and sdk.final_support[-1]),
            )

        self.record_state(t, data, sdk)
        token = sdk.reference_token(self.standing, 0, rot(data.xquat[sdk.base]).inv())
        # The release omits the robot-mode flag and takes the real ten-tick proprioceptive history.
        reference = torch.from_numpy(token[1:].astype(np.float32)).reshape(1, -1)
        inputs = torch.cat((reference, obs["actor_obs"].reshape(1, -1)), dim=1)
        target = self.sonic(inputs).reshape(24).numpy().clip(-20, 20)
        self.standing_ticks += 1
        phase = min(1.0, self.standing_ticks / BLEND_TICKS)
        weight = phase**2 * (3 - 2 * phase)
        command = self.last_rise + weight * (target - self.last_rise) if weight < 1 else target
        self.max_target_step_rad = max(
            self.max_target_step_rad, float(np.max(np.abs((command - self.previous) * sdk.scale)))
        )
        self.previous = command.copy()
        return torch.from_numpy(command)


def load_standing(release, sdk):
    spec = read(release)
    interface = read(release.parent / "interface.json")
    path = release.parent / spec["filename"]
    if (
        (spec["source_job"], spec["source_update"]) != ("400798", 500)
        or digest(path) != spec["sha256"]
        or spec["sha256"] != interface["model_sha256"]
        or spec["source_sha256"] != interface["checkpoint_sha256"]
        or list(sdk.names) != interface["joint_names"]
        or not np.array_equal(sdk.offset, interface["action_offset_rad"])
        or not np.array_equal(sdk.scale, interface["action_scale"])
    ):
        raise ValueError("Standing release and SDK action interface differ")
    return torch.jit.load(str(path), map_location="cpu").eval()


def standing_control(sdk, sonic):
    """Measure the same standing release starting from its native pose in the same plant."""
    ref = standing_reference(sdk)
    data = SDKWalk.init(sdk, ref)
    history = [deque(maxlen=10) for _ in range(5)]
    previous = np.zeros(24)
    fifo = deque()
    xy = []
    supported = []
    for _ in range(200):
        obs = SDKWalk.observations(sdk, data, ref, 0, previous, history)
        inputs = torch.cat((obs["tokenizer"][:, 0, 1:], obs["actor_obs"][:, 0]), dim=-1)
        previous = sonic(inputs).reshape(24).numpy().clip(-20, 20)
        advance(sdk, data, previous, fifo)
        feet = sdk.floor_bodies(data)
        supported.append(
            bool(
                feet
                and feet.issubset(sdk.feet)
                and data.xpos[sdk.base, 2] > 0.65
                and data.xmat[sdk.base, 8] > 0.85
            )
        )
        xy.append(data.qpos[:2].copy())
    drift = np.linalg.norm(np.array(xy[100:]) - xy[99], axis=1).max()
    return dict(
        ticks=len(xy),
        final_window_ticks=100,
        upright_feet_only_ticks=sum(supported[100:]),
        max_drift_m=float(drift),
        standing_hold=bool(all(supported[100:]) and drift <= 0.20),
    )


def paired(sdk, cfg, net, sonic, ref, archived):
    seed = archived["seed"]
    end = archived["hold"]["source_ticks"]
    args = (net, end, len(ref["future"]))
    baseline = RecordedRise(*args)
    observed = evaluate(sdk, cfg, net, ref, seed, end, controller=baseline)
    if any(archived[k] != value for k, value in observed.items()):
        raise ValueError("Rise-only physics did not reproduce")
    actor = SonicStandingCommand(*args, sonic, sdk)
    measured = evaluate(sdk, cfg, net, ref, seed, end, controller=actor)
    count = len(actor.actions)
    if observed["reset"] != measured["reset"] or not np.array_equal(actor.actions, baseline.actions[:count]):
        raise ValueError("Initial state or pre-handoff actions differ")
    if actor.transition is None and observed != measured:
        raise ValueError("A trial without a handoff must match the baseline throughout")
    if count + actor.standing_ticks != len(baseline.actions):
        raise ValueError("Missing control ticks")
    return dict(
        measured=measured,
        transition=actor.transition,
        standing_ticks=actor.standing_ticks,
        matching_rise_ticks=count,
        first_support_loss=actor.first_support_loss,
        max_target_step_rad=actor.max_target_step_rad,
    )


def summarize(cases):
    rolls = [r for r in cases if r["group"] == "roll"]
    knees = [r for r in cases if r["group"] == "knee"]
    if (len(rolls), len(knees)) != (16, 12) or len({(r["key"], r["measured"]["seed"]) for r in cases}) != 28:
        raise ValueError("Missing paired training-panel results")
    seeds_by_clip = {}
    for row in cases:
        seeds_by_clip.setdefault(row["key"], set()).add(row["measured"]["seed"])
    if len(seeds_by_clip) != 14 or any(len(seeds) != 2 for seeds in seeds_by_clip.values()):
        raise ValueError("Each training recording needs both physical starts")
    people = sorted(
        {r["person"] for r in rolls if all(x["measured"]["task_hold"] for x in rolls if x["key"] == r["key"])}
    )
    losses = [
        [r["key"], r["measured"]["seed"]] for r in rolls if any(r["previous"]) and not r["measured"]["task_hold"]
    ]
    metrics = dict(
        knee_strict=sum(r["measured"]["strict_hold"] for r in knees),
        roll_loaded=sum(r["measured"]["task_hold"] for r in rolls),
        roll_boundary=sum(r["measured"]["hold"]["source_recovered"] for r in rolls),
        roll_native=sum(r["measured"]["native_hold"] for r in rolls),
        reserved_loaded=sum(r["measured"]["task_hold"] for r in rolls if r["person"] == "A416"),
        prior_losses=len(losses),
        transitions=sum(r["transition"] is not None for r in cases),
        standing_frames=sum(r["standing_ticks"] for r in cases),
    )
    eligible = metrics["knee_strict"] == 12 and not losses and len(people) >= 2 and "A416" in people
    return dict(
        metrics=metrics, losses=losses, people=people, eligible=eligible, delay_ms=0, independent_test_used=False
    )


@torch.inference_mode()
def run(teacher, release, prior, roll_panel, knee_panel, work, preflight=False):
    name = "preflight.json" if preflight else "cases.json"
    if (work / name).exists():
        raise FileExistsError(work / name)
    torch.set_num_threads(1)
    cfg = settings()
    sdk = robot(cfg)
    net = load_teacher(teacher)
    sonic = load_standing(release, sdk)
    dataset = read(teacher / "dataset.json")
    if digest(roll_panel) != dataset["roll_panel"] or digest(knee_panel) != dataset["knee_panel"]:
        raise ValueError("Changed training panel")
    rows = read(roll_panel)["motions"] + [
        r for r in read(knee_panel)["motions"] if r["key"] in dataset["knee_keys"]
    ]
    if len(rows) != 14 or any(r["split"] != "train" for r in rows):
        raise ValueError("Unexpected training records")
    refs = load_floor_references(cfg, rows)
    calibration = standing_control(sdk, sonic)
    if preflight:
        i = read(teacher / "selection.json")["update"]
        first = next(r for r in read(teacher / "fit-probes.json") if r["update"] == i)["roll"][0]
        key = dataset["fit"][0]
        result = paired(sdk, cfg, net, sonic, refs[key], first)
        if result["standing_ticks"] < BLEND_TICKS:
            raise ValueError("Fit-only check did not exercise SONIC")
        write(work / name, dict(key=key, neutral_stand=calibration, **result))
        return
    if calibration != read(work / "preflight.json")["neutral_stand"]:
        raise ValueError("Neutral standing physics did not reproduce preflight")
    write(work / "standing-control.json", calibration)
    past = {(r["key"], r["seed"]): r for r in read(prior)["cases"]}
    score = read(teacher / "score.json")
    if (
        len(past) != 28
        or score["independent_test_used"]
        or digest(teacher / "selection.json") != score["selection"]
    ):
        raise ValueError("Invalid baseline provenance")
    cases = []
    for row in rows:
        key = row["key"]
        roll = key in score["results"]
        for archived in score["results"][key]["cases"] if roll else score["knee"][key]:
            p = past[key, archived["seed"]]
            if (
                archived["reset"] != p["reset"]
                or archived["task_hold" if roll else "strict_hold"] != p["controls"][0]
            ):
                raise ValueError("Historical controls and rise teacher differ")
            result = paired(sdk, cfg, net, sonic, refs[key], archived)
            cases.append(
                dict(
                    key=key,
                    person=row["subject"],
                    group="roll" if roll else "knee",
                    previous=[*p["controls"], p["old_preview"], p["new_preview"], p["velocity"]],
                    **result,
                )
            )
            write(work / name, cases)
    write(work / "audit.json", dict(cases=digest(work / name), **summarize(cases)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "release", "prior", "roll-panel", "knee-panel", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(**vars(parser.parse_args()))
