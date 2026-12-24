"""Compare three measured poses with ankle-inclusive SMPL-24 replay on paired SDK rollouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
from pathlib import Path
import tempfile

import joblib
import mujoco
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.bones_retarget import G1_XML, load_csv
from pm01.evaluate import SDKWalk, build_references, settings, simulate
from pm01.headset_reference import ReferenceReplay, load, tracker_recording
from pm01.modalities import ModeController, Replay, human_recording, load_actor
from pm01.paths import CONFIG, SDK, digest, read, write
from pm01.pico_recording import pose_frames
from pm01.smpl_stream import buffered_packets


def full_body_agent(row, n):
    local, quat = human_recording(args.smpl_dir / (row["key"] + ".pkl"))
    if len(local) < n - 2 or (n != 500 and abs(len(local) - n) > 2):
        raise ValueError("Unpaired SMPL " + row["key"])
    local, quat = local[:n], quat[:n]
    with tempfile.TemporaryDirectory() as tmp:
        recording = Path(tmp) / "pose_000000.npz"
        np.savez(recording, smpl_joints=local, body_quat_w=quat, frame_index=np.arange(len(local)))
        windows = list(
            buffered_packets(
                pose_frames(recording),
                getattr(args, "smpl_lookahead", 9),
                forecast=getattr(args, "smpl_forecast", False),
                pose_forecast=pico_model,
            )
        )
    np.testing.assert_array_equal(np.stack([p["local_joints"][0] for p in windows]), local)
    packets = {k: np.stack([p[k] for p in windows]) for k in ("local_joints", "root_wxyz")}
    return Replay(smpl, "smpl_stream", packets)


@torch.inference_mode()
def evaluate(row):
    ref = refs[row["key"]]
    n = len(ref["future"])
    sdk = SDKWalk(cfg)
    if args.tracker:
        path = args.bones / row["source"]
        if digest(path) != row["sha256"]:
            raise ValueError("Unexpected source digest " + row["key"])
        q = load_csv(path, gnames)[0]
        if len(q) < n - 2 or (n != 500 and abs(len(q) - n) > 2):
            raise ValueError("Unpaired source " + row["key"])
        xyz, rotations = tracker_recording(q[:n], g, ankles=getattr(tracker, "ankles", False))
        valid = None
        bilateral = getattr(args, "both_ankles_dropout", False)
        reconnect = getattr(args, "alternating_ankle_reconnect", False)
        if getattr(args, "ankle_dropout", False) or bilateral or reconnect:
            if not getattr(tracker, "ankles", False):
                raise ValueError("Ankle dropout requires five-point weights")
            valid = np.ones((len(xyz), 2), dtype=bool)
            if reconnect:
                valid[18:43, 1] = False
                valid[43:109, 0] = False
                valid[66:88, 1] = False
            elif bilateral:
                start = len(xyz) // 4
                valid[start : start + 100] = False
            else:
                for side, start in enumerate((len(xyz) // 4, len(xyz) // 2)):
                    valid[start : start + 20, side] = False
        effective = valid
        if getattr(args, "ankle_support_memory", False):
            from pm01.ankle_support_memory import infer_support

            xyz, rotations, effective = infer_support(xyz, rotations, valid)
        replay_cls = ReferenceReplay
        options = {}
        if getattr(args, "recorded_channels", None):
            from pm01.tracker_reference_probe import RecordedChannels, token_columns

            replay_cls = RecordedChannels
            options["columns"] = token_columns(sdk.names, args.recorded_channels)
        replay = replay_cls(
            actor,
            tracker,
            xyz,
            rotations,
            ankle_valid=effective,
            hold_planted=getattr(args, "hold_planted_ankle", False),
            **options,
        )
    else:
        replay = full_body_agent(row, n)
    nominal = sdk.kd.copy()
    cases = []
    for damping, gain in (("nominal", nominal), ("sdk", nominal.clip(*clamp))):
        sdk.kd = gain
        for delay in (0, 20, 40):
            result = simulate(
                sdk,
                cfg,
                replay,
                ref,
                delay // 20,
                record_arms=True,
                record_ankles=getattr(args, "measure_ankles", False),
            )
            physical_frames = len(result.pop("velocity_xy_m_s"))
            if getattr(args, "ankle_support_memory", False):
                filled = effective & ~valid
                result["imputed_ankle_frames"] = filled[:physical_frames].sum(axis=0).tolist()
            if args.tracker and bilateral:
                missing = ~valid.all(axis=1)
                result["bilateral_missing_frames"] = int(missing[:physical_frames].sum())
                result["frames_after_reconnection"] = max(0, physical_frames - (start + 100))
            if args.tracker and reconnect:
                measured = valid[:physical_frames].sum(axis=1)
                result["one_ankle_frames"] = int(np.count_nonzero(measured == 1))
                result["both_ankles_missing_frames"] = int(np.count_nonzero(measured == 0))
                result["frames_after_reconnection"] = max(0, physical_frames - 109)
            cases.append(
                dict(
                    clip=row["key"],
                    subject=row["subject"],
                    damping=damping,
                    delay_ms=delay,
                    duration_s=n / 50,
                    **(
                        {"filled_ankle_frames": replay.filled_ankle_frames}
                        if getattr(args, "hold_planted_ankle", False)
                        else {}
                    ),
                    **result,
                )
            )
    return cases


def run(a):
    global args, actor, tracker, smpl, cfg, g, gnames, clamp, refs, pico_model
    if getattr(a, "ankle_support_memory", False) and (
        not a.tracker
        or not getattr(a, "alternating_ankle_reconnect", False)
        or any(
            getattr(a, k, None)
            for k in (
                "three_point_fallback",
                "hold_planted_ankle",
                "recorded_channels",
                "ankle_dropout",
                "both_ankles_dropout",
            )
        )
    ):
        raise ValueError("Ankle support memory requires the alternating five-point outage alone")
    args = a
    pico_model = None
    if getattr(a, "pico_forecast", None):
        from pm01.pico_forecast import AdaptivePoseForecast, PoseForecast

        predictor_type = AdaptivePoseForecast if getattr(a, "pico_adaptive", False) else PoseForecast
        pico_model = predictor_type(a.pico_forecast)
    torch.set_num_threads(1)
    cfg = settings()
    actor = load_actor(a.policy)
    g = mujoco.MjModel.from_xml_path(str(G1_XML))
    gnames = [g.joint(i).name for i in range(1, g.njnt)]
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    if a.tracker:
        tracker = load(a.tracker)
        if getattr(a, "three_point_fallback", None):
            from pm01.headset_reference import AnkleFallback

            tracker = AnkleFallback(tracker, load(a.three_point_fallback)).eval()
    else:
        state = torch.load(a.smpl, map_location="cpu", weights_only=True)
        adapter_source = getattr(a, "smpl_source_policy", None) or a.policy
        if state["controller"] != digest(adapter_source) or state["mode"] != "smpl":
            raise ValueError("SMPL weights do not match this controller")
        smpl = ModeController(actor, "smpl")
        smpl.load_adapter(state)
        smpl.eval()
    plan = read(a.plan)
    if a.split == "development":
        with (CONFIG / "motions.tsv").open() as f:
            catalog = {r["key"]: r for r in csv.DictReader(f, delimiter="\t") if r["split"] == "validation"}
        rows = [catalog[k] for k in plan[a.split]]
        data = joblib.load(a.library, mmap_mode="r")
        with tempfile.TemporaryDirectory() as folder:
            refs = build_references(cfg, Path(folder), {r["key"]: data[r["key"]] for r in rows})
    elif a.split == "recordings":
        rows = plan[a.split]
        clips = {}
        for row in rows:
            file = a.clips / (row["key"] + ".pkl")
            receipt = read(file.with_suffix(".json"))
            if not receipt["accepted"] or digest(file) != receipt["sha256"]:
                raise ValueError("Invalid original full-length reference " + row["key"])
            clips[row["key"]] = joblib.load(file)
        with tempfile.TemporaryDirectory() as folder:
            refs = build_references(cfg, Path(folder), clips)
    else:
        rows = plan[a.split]
        refs = {r["key"]: joblib.load(a.refs / (r["key"] + ".pkl"))["reference"] for r in rows}
    missing = [r["key"] for r in rows if a.smpl and not (a.smpl_dir / (r["key"] + ".pkl")).is_file()]
    rows = [r for r in rows if r["key"] not in missing]
    if not rows:
        raise ValueError("No paired inputs available")
    metadata = dict(
        split=a.split,
        ankle_dropout=getattr(a, "ankle_dropout", False),
        smpl_forecast=getattr(a, "smpl_forecast", False),
        buffer_ms=int(tracker.offsets[-1]) * 20 if a.tracker else 20 * getattr(a, "smpl_lookahead", 9),
        policy_sha256=digest(a.policy),
        input_weights_sha256=digest(a.tracker or a.smpl),
        plan_sha256=digest(a.plan),
        input=("head_hands_and_ankles" if getattr(tracker, "ankles", False) else "head_and_hands")
        if a.tracker
        else "simulated_pico_smpl24",
        missing_recordings=missing,
        independent_test_used=False,
    )
    if pico_model is not None:
        metadata["pico_forecast_sha256"] = digest(a.pico_forecast)
        metadata["pico_adaptive"] = getattr(a, "pico_adaptive", False)
    if getattr(a, "smpl_source_policy", None):
        metadata["adapter_training_controller_sha256"] = state["controller"]
    if getattr(a, "both_ankles_dropout", False):
        metadata["simultaneous_ankle_dropout_frames"] = 100
    if getattr(a, "alternating_ankle_reconnect", False):
        metadata["alternating_ankle_reconnect"] = True
    if getattr(a, "three_point_fallback", None):
        metadata["three_point_fallback_sha256"] = digest(a.three_point_fallback)
    if getattr(a, "recorded_channels", None):
        metadata["diagnostic_recorded_channels"] = a.recorded_channels
    if getattr(a, "measure_ankles", False):
        metadata["measure_ankles"] = True
    if getattr(a, "ankle_support_memory", False):
        metadata["ankle_support_memory"] = "g1-sole-v1"
    if getattr(a, "hold_planted_ankle", False):
        metadata["hold_planted_ankle"] = True
    partial = a.output.with_suffix(".partial.json")
    cases = []
    if partial.exists():
        previous = read(partial)
        if {k: v for k, v in previous.items() if k != "cases"} != metadata:
            raise ValueError("Partial results do not match the current experiment")
        cases = previous["cases"]
        completed = {r["clip"] for r in cases}
        expected = {(gain, delay) for gain in ("nominal", "sdk") for delay in (0, 20, 40)}
        for key in completed:
            subset = [r for r in cases if r["clip"] == key]
            if len(subset) != 6 or {(r["damping"], r["delay_ms"]) for r in subset} != expected:
                raise ValueError("Incomplete paired physics results for " + key)
        if not completed.issubset({r["key"] for r in rows}):
            raise ValueError("Unexpected clip in partial results")
        rows = [r for r in rows if r["key"] not in completed]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for group in pool.map(evaluate, rows):
            cases.extend(group)
            print(group[0]["clip"], sum(r["completed"] for r in group), flush=True)
            write(partial, dict(cases=cases, **metadata))
    summary = dict(
        completed=sum(r["completed"] for r in cases),
        conditions=len(cases),
        mean_s=float(np.mean([r["survival_s"] for r in cases])),
    )
    write(a.output, dict(summary=summary, cases=cases, **metadata))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "plan", "output", "bones"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("refs", "library", "smpl-dir", "clips"):
        p.add_argument("--" + name, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smpl", type=Path)
    mode.add_argument("--tracker", type=Path)
    p.add_argument("--split", choices=("development", "confirmation", "recordings"), required=True)
    p.add_argument(
        "--measure-ankles",
        action="store_true",
        help="Record per-foot tracking and world height error for matched-frame comparisons",
    )
    p.add_argument(
        "--smpl-forecast", action="store_true", help="Extrapolate unobserved SMPL frames from measured motion"
    )
    p.add_argument(
        "--pico-adaptive", action="store_true", help="Weight short PICO forecasts using observed errors"
    )
    p.add_argument("--pico-forecast", type=Path, help="Learned 60 ms local-joint PICO prediction")
    p.add_argument("--smpl-lookahead", type=int, choices=range(10), default=9)
    p.add_argument(
        "--smpl-source-policy", type=Path,
        help="Evaluate a frozen SMPL adapter on another decoder. Supply its original training controller.",
    )
    outages = p.add_mutually_exclusive_group()
    outages.add_argument(
        "--alternating-ankle-reconnect", action="store_true",
        help="Replay successive left-only, right-only, no-ankle and right-only intervals before reconnection",
    )
    outages.add_argument(
        "--ankle-dropout", action="store_true",
        help="Drop each ankle for 0.4 s, left at one quarter and right at halfway"
    )
    outages.add_argument(
        "--both-ankles-dropout", action="store_true",
        help="Drop both ankles for 2 s at one quarter of each recording"
    )
    p.add_argument("--three-point-fallback", type=Path, help="Head-and-hands weights with matching sensor offsets")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--recorded-channels",
        choices=("legs", "upper", "orientation", "trajectory", "root", "legs_and_root", "full"),
        help="SDK diagnostic using the exact retargeted recording for these reference channels",
    )
    p.add_argument(
        "--hold-planted-ankle",
        action="store_true",
        help="Hold only recently stationary ankles in world space during brief outages",
    )
    p.add_argument(
        "--ankle-support-memory",
        action="store_true",
        help="Infer static G1 sole support in the alternating ankle reconnection probe",
    )
    a = p.parse_args()
    if a.smpl_source_policy and not a.smpl:
        p.error("--smpl-source-policy requires --smpl")
    if (a.both_ankles_dropout or a.alternating_ankle_reconnect or a.three_point_fallback) and not a.tracker:
        p.error("Ankle disconnection and fallback require the five-point tracker input")
    if a.recorded_channels and not a.tracker:
        p.error("Recorded reference channel comparisons require tracker input")
    if a.pico_adaptive and not a.pico_forecast:
        p.error("--pico-adaptive requires --pico-forecast")
    if a.pico_forecast and (not a.smpl or a.smpl_lookahead != 3):
        p.error("A PICO forecast requires SMPL input with 60 ms lookahead")
    if a.hold_planted_ankle and not a.tracker:
        p.error("Stationary ankle holding requires a tracker adapter")
    if (
        (a.split == "development" and not a.library)
        or (a.split == "confirmation" and not a.refs)
        or (a.smpl and not a.smpl_dir)
        or (a.split == "recordings" and not a.clips)
        or a.workers < 1
    ):
        p.error("Missing input for this split or modality, or invalid worker count")
    run(a)
