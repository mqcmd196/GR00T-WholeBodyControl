"""Paired robot-reference, raw encoder and adapted encoder evaluation on unseen actors."""

import argparse
import csv
import os
from pathlib import Path
import tempfile

import joblib
import numpy as np
import torch


def run(a):
    import mujoco
    from omegaconf import OmegaConf
    import wandb

    from pm01.bones_retarget import G1_XML, load_csv
    from pm01.evaluate import SDKWalk, build_references, settings, simulate
    from pm01.modalities import ModeController, Replay, human_recording, load_actor, vr_from_g1
    from pm01.paths import CONFIG, SDK, digest, write

    torch.set_num_threads(1)
    cfg = settings()
    sdk = SDKWalk(cfg)
    g = mujoco.MjModel.from_xml_path(str(G1_XML))
    names = [g.joint(i).name for i in range(1, g.njnt)]
    data = joblib.load(a.library, mmap_mode="r")
    with (CONFIG / "motions.tsv").open() as f:
        candidates = [
            r
            for r in csv.DictReader(f, delimiter="\t")
            if r["split"] == "validation" and r["key"] in data and r["source"].endswith(".csv")
        ]
    if not candidates:
        raise ValueError("No BONES validation clips")
    if a.offset >= len(candidates):
        raise ValueError("Validation offset is beyond the available clips")
    chosen = np.random.default_rng(a.seed).permutation(len(candidates))[
        a.offset : a.offset + a.count
    ]
    rows = [candidates[i] for i in chosen]
    policy_sha = digest(a.policy)
    robot = load_actor(a.policy)
    controllers = {"robot": robot}
    component_probe = getattr(a, "vr_component_probe", False)
    leg_fit_path = getattr(a, "vr_leg_fit", None)
    leg_fit = None
    if not a.tracker_only:
        adapters = {"smpl": a.smpl_adapter, "vr": a.vr_adapter}
        if component_probe or leg_fit_path:
            adapters = {"vr": a.vr_adapter}
        elif a.smpl_stream_only:
            adapters = {"smpl": a.smpl_adapter}
        for mode, path in adapters.items():
            for label in ("public", "aligned"):
                ctl = ModeController(controllers["robot"], mode)
                if label == "aligned":
                    ck = torch.load(path, map_location="cpu", weights_only=True)
                    if ck["mode"] != mode or ck["controller"] != policy_sha:
                        raise ValueError("Mismatched adapter")
                    ctl.load_adapter(ck)
                controllers[mode + "_" + label] = ctl.eval()
    if a.smpl_stream_only:
        smpl = controllers["smpl_aligned"]
        methods = getattr(a, "smpl_methods", None) or ("hold", "predict")
        controllers = {"smpl_aligned": smpl, **{"smpl_" + m: smpl for m in methods}}
    planner = None
    if leg_fit_path:
        from pm01.tracker_leg_fit import TrackerLegFit

        leg_fit = TrackerLegFit(leg_fit_path)
        controllers = {"vr_fitted_legs": controllers["vr_aligned"]}
    elif a.headset or a.headset_only or component_probe:
        from pm01.planner import Planner

        planner = Planner(a.planner)
        controllers["vr_headset"] = controllers["vr_aligned"]
        if component_probe:
            vr = controllers["vr_aligned"]
            controllers = dict(
                vr_aligned=vr, vr_headset=vr, vr_tracked_upper=vr, vr_planned_legs=vr
            )
        elif a.headset_only:
            controllers = {"vr_headset": controllers["vr_headset"]}
    if a.tracker_adapter:
        actor = robot
        if a.tracker_only:
            controllers = {}
        for name, path in [("headset", a.tracker_adapter), ("headset_parent", a.tracker_baseline)]:
            if path is None:
                continue
            controller = ModeController(actor, "headset")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["mode"] != "headset" or checkpoint["controller"] != policy_sha:
                raise ValueError("Headset adapter does not match the robot controller")
            controller.load_adapter(checkpoint)
            controllers[name] = controller.eval()
    tracker_fits = {}
    sources = {"headset_reference":getattr(a,"tracker_reference",None),
               "ankle_reference":getattr(a,"ankle_reference",None)}
    if any(sources.values()):
        from pm01.headset_reference import ReferenceReplay, load, tracker_recording

        for label,path in sources.items():
            if path is None:
                continue
            fit=load(path)
            if bool(getattr(fit,"ankles",False))!=(label=="ankle_reference"):
                raise ValueError("Tracker weight sensor count mismatches the requested evaluation")
            tracker_fits[label]=fit
            controllers[label]=robot
    clipdict = {r["key"]: data[r["key"]] for r in rows}
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), clipdict)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    cases = []
    missing_smpl = []
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=a.project,
        group=os.environ.get("PM01_GROUP"),
        name="pm01-multimodal-validation",
        dir=str(a.output.parent),
        mode="disabled" if a.no_wandb else "online",
    ) as run:
        for evaluated_clips, row in enumerate(rows, 1):
            key = row["key"]
            q = load_csv(a.bones / row["source"], names)[0]
            n = len(refs[key]["dof_pos"])
            if n == 500 and len(q) >= n:
                q = q[:n]
            elif abs(len(q) - n) > 2:
                raise ValueError(f"Unpaired robot and virtual tracker motion: {key}")
            vr = vr_from_g1(q, g)
            packets = {"vr": vr}
            if any(name.startswith("smpl") for name in controllers):
                recording_path = a.smpl_dir / (key + ".pkl")
                if recording_path.is_file():
                    joint, root = human_recording(recording_path)
                    if n == 500 and len(joint) >= n:
                        joint, root = joint[:n], root[:n]
                    elif abs(len(joint) - n) > 2:
                        raise ValueError(f"Unpaired robot and SMPL motion: {key}")
                    packets["smpl"] = dict(local_joints=joint, root_wxyz=root)
                    if a.smpl_stream_only:
                        from pm01.smpl_stream import recording as smpl_recording

                        pose = joblib.load(recording_path)["pose_aa"][:n]
                        for method in methods:
                            packets["smpl_" + method] = smpl_recording(pose, method)
                else:
                    missing_smpl.append(key)
            if a.tracker_adapter:
                from pm01.headset import recording

                packets["headset"] = recording(q[: len(vr["position"])], vr)
            if planner is not None or leg_fit is not None:
                from pm01.vr_legs import tracker_packets

                tracked = tracker_packets(q[: len(vr["position"])], vr, planner, leg_fit=leg_fit)
                packets["vr_fitted_legs" if leg_fit is not None else "vr_headset"] = tracked
                if component_probe:
                    packets["vr_tracked_upper"] = {
                        **tracked, "lower_q": vr["lower_q"], "lower_dq": vr["lower_dq"]
                    }
                    packets["vr_planned_legs"] = {
                        **vr, "lower_q": tracked["lower_q"], "lower_dq": tracked["lower_dq"]
                    }
            for name, ctl in controllers.items():
                if name.startswith("smpl") and "smpl" not in packets:
                    continue
                if name in tracker_fits:
                    xyz, rotations = tracker_recording(q, g, ankles=name=="ankle_reference")
                    agent = ReferenceReplay(robot, tracker_fits[name], xyz, rotations)
                elif name == "robot":
                    agent = ctl
                elif a.smpl_stream_only and name != "smpl_aligned":
                    agent = Replay(ctl, "smpl_stream", packets[name])
                else:
                    mode = name.split("_")[0]
                    agent = Replay(ctl, mode, packets.get(name, packets[mode]))
                for damping, kd in [("nominal", nominal), ("sdk", nominal.clip(*clamp))]:
                    sdk.kd = kd
                    for delay in (0, 20, 40):
                        with torch.inference_mode():
                            result = simulate(
                                sdk,
                                cfg,
                                agent,
                                refs[key],
                                delay // 20,
                                record_arms=bool(tracker_fits),
                            )
                        result.pop("velocity_xy_m_s")
                        cases.append(
                            dict(
                                clip=key,
                                subject=row["subject"],
                                mode=name,
                                damping=damping,
                                delay_ms=delay,
                                **result,
                            )
                        )
            write(a.output.with_suffix(".partial.json"), dict(cases=cases))
            run.log(
                dict(
                    evaluated_clips=evaluated_clips,
                    total_clips=len(rows),
                    physical_rollouts=len(cases),
                )
            )
        summary = {}
        for name in controllers:
            by = [r for r in cases if r["mode"] == name]
            summary[name] = dict(
                completed=sum(r["completed"] for r in by),
                conditions=len(by),
                mean_s=float(np.mean([r["survival_s"] for r in by])) if by else None,
            )
            run.summary.update({name + "/" + k: v for k, v in summary[name].items()})
        write(
            a.output,
            dict(
                cases=cases,
                summary=summary,
                validation_seed=a.seed,
                validation_offset=a.offset,
                unavailable_smpl_keys=missing_smpl,
                independent_test_used=False,
                policy_sha256=policy_sha,
                tracker_sha256={
                    label: digest(path)
                    for label, path in [
                        ("headset", a.tracker_adapter),
                        ("headset_parent", a.tracker_baseline),
                    ]
                    if path
                },
                tracker_reference_sha256=digest(a.tracker_reference) if sources["headset_reference"] else None,
                tracker_reference_buffer_ms=180 if tracker_fits else None,
                ankle_reference_sha256=digest(a.ankle_reference) if sources["ankle_reference"] else None,
                virtual_vr=True,
                vr_lower_body={
                    "vr_aligned": "source G1 leg reference",
                    "vr_headset": "planner output from three points",
                    "headset": "only three measured points and past history",
                    **(
                        {
                            "vr_tracked_upper": "three-point calibration with source G1 leg reference",
                            "vr_planned_legs": "source upper body and root with planner leg targets",
                        }
                        if component_probe
                        else {}
                    ),
                    **(
                        {
                            "vr_fitted_legs": "leg angles and speeds fitted from causal head and hand history"
                        }
                        if leg_fit_path
                        else {}
                    ),
                },
                **(
                    {"vr_adapter_sha256": digest(a.vr_adapter)}
                    if component_probe or leg_fit_path
                    else {}
                ),
                **({"leg_fit_sha256": digest(leg_fit_path)} if leg_fit_path else {}),
                wandb_url=run.url,
            ),
        )
        if not a.no_wandb:
            run.save(str(a.output), base_path=str(a.output.parent), policy="now")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in (
        "work",
        "policy",
        "library",
        "bones",
        "output",
    ):
        p.add_argument("--" + n, type=Path, required=True)
    for n in ("smpl-dir", "smpl-adapter", "vr-adapter"):
        p.add_argument("--" + n, type=Path)
    p.add_argument(
        "--tracker-baseline",
        type=Path,
        help="Evaluate a paired parent adapter on identical motions and physics",
    )
    p.add_argument("--sdk", type=Path)
    p.add_argument("--tracker-adapter", type=Path)
    p.add_argument("--ankle-reference",type=Path,help="Evaluate a five-tracker estimator with measured ankles")
    p.add_argument("--tracker-only", action="store_true")
    p.add_argument(
        "--tracker-reference",
        type=Path,
        help="Compare a buffered three-point to robot reference estimator",
    )
    p.add_argument(
        "--smpl-stream-only",
        action="store_true",
        help="Compare single-frame SMPL methods with recorded pose lookahead",
    )
    p.add_argument(
        "--smpl-methods", choices=("hold", "predict", "buffered"), nargs="+",
        help="Preview methods for --smpl-stream-only (default: hold and predict)",
    )
    p.add_argument(
        "--headset",
        action="store_true",
        help="Also score causal headset-only input with planned leg motion",
    )
    p.add_argument(
        "--headset-only",
        action="store_true",
        help="Score only the three-point stream with planned legs",
    )
    p.add_argument("--planner", type=Path)
    p.add_argument("--vr-leg-fit", type=Path, help="Score three-point VR with a training-only leg fit")
    p.add_argument(
        "--vr-component-probe", action="store_true",
        help="Cross reference and three-point upper-body/root inputs with reference and planner legs",
    )
    p.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip this many entries of the fixed evaluation permutation",
    )
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    a = p.parse_args()
    if a.smpl_methods and not a.smpl_stream_only:
        p.error("--smpl-methods requires --smpl-stream-only")
    if a.tracker_only and not a.tracker_adapter:
        p.error("--tracker-only requires --tracker-adapter")
    if a.tracker_only and (a.headset or a.headset_only):
        p.error("Choose either --tracker-only or the planner headset panel")
    if a.smpl_stream_only and (a.tracker_only or a.tracker_adapter or a.headset or a.headset_only):
        p.error("--smpl-stream-only requires an SMPL-only panel")
    if a.smpl_stream_only and not (a.smpl_dir and a.smpl_adapter):
        p.error("The SMPL stream panel requires --smpl-dir and --smpl-adapter")
    if (a.vr_component_probe or a.vr_leg_fit) and (
        not a.vr_adapter or a.tracker_only or a.tracker_adapter
        or a.smpl_stream_only or a.headset or a.headset_only or (a.vr_component_probe and a.vr_leg_fit)
    ):
        p.error("A VR leg diagnostic requires --vr-adapter and its own panel")
    if not (a.tracker_only or a.smpl_stream_only or a.vr_component_probe or a.vr_leg_fit) and not all(
        (a.smpl_dir, a.smpl_adapter, a.vr_adapter)
    ):
        p.error("Multimodal evaluation requires --smpl-dir, --smpl-adapter and --vr-adapter")
    if a.tracker_baseline and not a.tracker_adapter:
        p.error("--tracker-baseline requires --tracker-adapter")
    if a.offset < 0:
        p.error("offset must be nonnegative")
    if a.count < 1:
        p.error("count must be positive")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    if a.sdk:
        os.environ["PM01_SDK"] = str(a.sdk.resolve())
    run(a)


if __name__ == "__main__":
    main()
