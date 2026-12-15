"""Fit and replay a discrete jump command with a fixed SONIC standing controller in the official SIM."""

import argparse
from collections import deque
from pathlib import Path
import tempfile

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import SDKWalk, build_references, settings, simulate, stand_pose
from pm01.hop_replay import HopStart
from pm01.hop_teacher import EPISODE_FRAMES, JumpTeacher, evaluate_jump
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write
from pm01.plant import standing_reference


def fit(a):
    source = read(a.sources)
    if digest(a.policy) != source["parent_sha256"]:
        raise ValueError("The jump teacher uses a different standing controller")
    a.out.mkdir(exist_ok=False, parents=True)
    sim = JumpTeacher(a.policy)
    bank = {}
    rows = []
    for b in source["bands"]:
        ms = b["delay_ms"]
        if b["split"] != "train" or digest(a.sources.parent / b["reference"]) != b["sha256"]:
            raise ValueError("Invalid training source")
        n = EPISODE_FRAMES
        sums = np.zeros((2, n, 24))
        counts = np.zeros((2, n), dtype=int)
        for i in range(a.starts):
            sequence = []

            def record(tick, touchdown, parent, label):
                idx = (0, tick) if touchdown is None else (1, tick - touchdown)
                sequence.append((idx, label - parent))

            r = sim.rollout(
                b["parameters"], (ms, ("sdk", "nominal")[i % 2], 713201 + i), b["feedback"], observe_action=record
            )
            rows.append(r)
            if r["success"]:
                for idx, residual in sequence:
                    sums[idx] += residual
                    counts[idx] += 1
        if not np.any(counts[0]) or (b["feedback"] and not np.any(counts[1])):
            raise ValueError(f"Missing completed demonstrations for {ms} ms")
        for phase in range(2):
            idx = np.flatnonzero(counts[phase])
            if len(idx):
                sums[phase, idx] /= counts[phase, idx, None]
                # Hold the last observed target when the current phase lasts longer than the training examples.
                sums[phase, idx[-1] + 1 :] = sums[phase, idx[-1]]
                sums[phase, : idx[0]] = sums[phase, idx[0]]
                if len(idx) != idx[-1] - idx[0] + 1:
                    raise ValueError("Interrupted training command")
        bank[str(ms)] = sums
        bank[f"feedback_{ms}"] = np.array(b["feedback"])
        bank[f"samples_{ms}"] = counts
    if set(k for k in bank if k.isdigit()) != {"0", "20", "40"}:
        raise ValueError("Incomplete training delay bands")
    np.savez_compressed(a.out / "command.npz", **bank)
    write(
        a.out / "fit.json",
        dict(
            standing_controller=digest(a.policy),
            sources=digest(a.sources),
            command=digest(a.out / "command.npz"),
            training=rows,
            task="Discrete jump command with the fixed SONIC balance actor",
            starts_per_delay=a.starts,
        ),
    )


class Command:
    def __init__(self, actor, standing, bank, ms):
        self.actor = actor
        self.ref = standing
        self.history = [deque(maxlen=10) for _ in range(5)]
        self.previous = np.zeros(24)
        self.sequence = bank[str(ms)]
        self.feedback = bool(bank[f"feedback_{ms}"])
        self.touchdown = None

    def at(self, obs, ref, t, data, sdk):
        # Contact samples through the last completed physics tick are available to this SIM command.
        if (
            self.feedback
            and self.touchdown is None
            and t > 46
            and sdk.contacts[-1]
            and not any(sdk.contacts[-4:-1])
        ):
            self.touchdown = t - 1
        token = sdk.observations(data, self.ref, 0, self.previous, self.history)
        out = self.actor(token).reshape(-1).numpy().clip(-20, 20)
        phase, tick = (0, t) if self.touchdown is None else (1, t - self.touchdown)
        self.previous = (out + self.sequence[phase, min(tick, EPISODE_FRAMES - 1)]).clip(-20, 20)
        return torch.from_numpy(self.previous)


def pitch_roll_joints(sdk):
    joints = [
        [i for i, n in enumerate(sdk.names) if part in n] for part in ("HIP_PITCH_", "ANKLE_PITCH_", "ANKLE_ROLL_")
    ]
    if not all(len(pair) == 2 for pair in joints):
        raise ValueError("Unexpected EDU axes")
    return joints


class BalancedHop(Command):
    def __init__(self, actor, standing, bank, ms, params, joints):
        super().__init__(actor, standing, bank, ms)
        self.params = params
        self.joints = joints

    def at(self, obs, ref, t, data, sdk):
        out = super().at(obs, ref, t, data, sdk).numpy()
        if t < 42:
            return torch.from_numpy(out)
        gain_hip, gain_ankle, rate_hip, rate_ankle, roll_pos, roll_rate = self.params
        R = data.xmat[sdk.base].reshape(3, 3)
        reference = ref["root_quat_w"][t]
        w, x, y, z = reference
        pitch_error = np.clip(-R[2, 0] - 2 * (w * y - z * x), -0.45, 0.45)
        roll_error = np.clip(R[2, 1] - 2 * (w * x + y * z), -0.45, 0.45)
        wx, wy = np.clip(data.qvel[3:5], -4, 4)
        corrections = (
            gain_hip * pitch_error + rate_hip * wy,
            gain_ankle * pitch_error + rate_ankle * wy,
            roll_pos * roll_error + roll_rate * wx,
        )
        for names, value in zip(self.joints, corrections, strict=True):
            out[names] += np.clip(value, -0.22, 0.22) / sdk.scale[names]
        self.previous = out.clip(-20, 20)
        return torch.from_numpy(self.previous)


@torch.inference_mode()
def replay(a, *, measure_hold=False):
    torch.set_num_threads(1)
    cfg = settings()
    if measure_hold:
        from pm01.sim_jump import LoadedHopStart, jump_and_hold

    start = LoadedHopStart if measure_hold else HopStart
    sdk = start(cfg, stand_pose(SDKWalk(cfg).names))
    actor = load_actor(a.policy)
    standing = standing_reference(sdk)
    drv = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param
    nominal = sdk.kd.copy()
    study = read(a.model / "fit.json")
    if (
        study["standing_controller"] != digest(a.policy)
        or study["sources"] != digest(a.sources)
        or study["command"] != digest(a.model / "command.npz")
    ):
        raise ValueError("Changed controller, command or reference registry")
    bands = read(a.sources)["bands"]
    motions = {}
    for b in bands:
        path = a.sources.parent / b["reference"]
        if b["split"] != "train" or digest(path) != b["sha256"]:
            raise ValueError("Changed command reference")
        motions[str(b["delay_ms"])] = joblib.load(path)
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), motions)
    gains = {}
    if a.balance is not None:
        selected = read(a.balance)
        gains = {int(k): np.asarray(v, dtype=float) for k, v in selected["by_delay"].items()}
        limits = np.array([1.3, 1.3, 0.25, 0.25, 1.2, 0.25])
        if (
            selected["source"] != study["command"]
            or set(gains) != {0, 20, 40}
            or any(v.shape != (6,) or not np.isfinite(v).all() or (abs(v) > limits).any() for v in gains.values())
        ):
            raise ValueError("Invalid feedback gains or incompatible hop command")
    landing_path = getattr(a, "landing", None)
    resume_tracking = getattr(a, "resume_tracking", False)
    if resume_tracking and landing_path is None:
        raise ValueError("Resuming reference tracking after landing requires a fitted jump correction")
    landing = None
    if landing_path is not None:
        from pm01.fit_hop_landing import LandingCommand, load_selection

        landing = load_selection(landing_path, study["standing_controller"], study["command"], study["sources"])
    action_paths = getattr(a, "action_policy", None) or []
    if isinstance(action_paths, Path):
        action_paths = [action_paths]
    jump_weights, jump_hashes = {}, {}
    if action_paths:
        from pm01.hop_action_policy import ActionCorrection

        for path in action_paths:
            band, weights = ActionCorrection.read(
                path, study["standing_controller"], study["sources"], study["command"]
            )
            if band in jump_weights:
                raise ValueError(f"Multiple jump action policies for {band}")
            jump_weights[band] = weights
            jump_hashes[f"{band[0]}-{band[1]}"] = digest(path)
    preview = getattr(a, "preview_40_sdk_alternative", None)
    if preview:
        from pm01.hop_preview import MeasuredJumpStart, PreviewJump

        if (40, "sdk") not in jump_weights:
            raise ValueError("The jump preview requires a primary 40 ms SDK action policy")
        band, alternative = ActionCorrection.read(
            preview, study["standing_controller"], study["sources"], study["command"]
        )
        if band != (40, "sdk") or digest(preview) == jump_hashes["40-sdk"]:
            raise ValueError("Expected a distinct 40 ms SDK alternative for the jump preview")
        preview_model = MeasuredJumpStart(cfg, stand_pose(sdk.names))
        preview_model.kd = nominal.clip(*drv.damping_clamp)
    joints = pitch_roll_joints(sdk)
    rows = []
    with np.load(a.model / "command.npz", allow_pickle=False) as bank:
        for ms in (0, 20, 40):
            for gain in ("sdk", "nominal"):
                sdk.kd = nominal.clip(*drv.damping_clamp) if gain == "sdk" else nominal
                for seed in a.seeds:
                    sdk.seed = seed
                    ref = refs[str(ms)]
                    controller = (
                        BalancedHop(actor, standing, bank, ms, gains[ms], joints)
                        if gains
                        else Command(actor, standing, bank, ms)
                    )
                    if landing is not None and ms == 40 and gain == "sdk":
                        controller = LandingCommand(controller, landing, sdk, resume_tracking=resume_tracking)
                    if (ms, gain) in jump_weights:
                        controller = ActionCorrection(jump_weights[ms, gain], actor)
                    if preview and (ms, gain) == (40, "sdk"):
                        controller = PreviewJump(preview_model, cfg, actor, jump_weights[ms, gain], alternative)
                    if measure_hold:
                        score = jump_and_hold(sdk, cfg, controller, actor, ref, ms // 20)
                        rows.append(dict(delay_ms=ms, damping=gain, seed=seed, **score))
                        continue
                    r = simulate(sdk, cfg, controller, ref, ms // 20)
                    r.pop("velocity_xy_m_s")
                    if preview and (ms, gain) == (40, "sdk"):
                        r["preview"] = controller.report
                    physical = evaluate_jump(
                        sdk.heights, sdk.contacts, sdk.posture, sdk.feet, expected_frames=len(ref["future"])
                    )
                    rows.append(dict(delay_ms=ms, damping=gain, seed=seed, **physical, **r))
    write(
        a.out,
        dict(
            standing_controller=digest(a.policy),
            command=study["command"],
            balance=digest(a.balance) if a.balance else None,
            **({"landing_sha256": digest(landing_path)} if landing_path else {}),
            **({"resume_tracking_tick": 80} if resume_tracking else {}),
            **({"action_policy_sha256_by_band": jump_hashes} if jump_hashes else {}),
            **({"preview_alternative_sha256": digest(preview)} if preview else {}),
            cases=rows,
            passed=sum(r["success"] and r["completed"] for r in rows),
            conditions=len(rows),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="method", required=True)
    for sub in ("fit", "replay"):
        cmd = subs.add_parser(sub)
        for k in ("policy", "sources", "out"):
            cmd.add_argument("--" + k, type=Path, required=True)
        if sub == "fit":
            cmd.add_argument("--starts", type=int, default=18)
        else:
            cmd.add_argument("--model", type=Path, required=True)
            adaptation = cmd.add_mutually_exclusive_group()
            adaptation.add_argument("--balance", type=Path, help="Fitted SIM pitch and roll feedback selection")
            adaptation.add_argument(
                "--landing", type=Path, help="SIM landing correction trained for SDK damping at 40 ms"
            )
            adaptation.add_argument(
                "--action-policy",
                type=Path,
                action="append",
                help="Learned jump correction from SONIC state. Repeat for each damping and delay setting.",
            )
            cmd.add_argument(
                "--resume-tracking",
                action="store_true",
                help="Return control to the SONIC reference policy after 1.6 s of the corrected 40 ms SDK jump",
            )
            cmd.add_argument("--seeds", type=int, nargs="+", required=True)
            cmd.add_argument(
                "--preview-40-sdk-alternative", type=Path,
                help="Preview two jump policies from measured standing pose before a 40 ms SDK jump",
            )
    a = p.parse_args()
    if a.method == "fit":
        if a.starts < 2:
            p.error("At least two training starts are needed")
        fit(a)
    else:
        if len(set(a.seeds)) != len(a.seeds):
            p.error("Expected different starts")
        replay(a)
