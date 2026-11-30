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
    import wandb
    from pm01.bones_retarget import G1_XML, load_csv
    from pm01.evaluate import build_references, settings, SDKWalk, simulate
    from pm01.modalities import ModeController, Replay, human_recording, load_actor, vr_from_g1
    from pm01.paths import CONFIG, SDK, write, digest
    from omegaconf import OmegaConf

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
    chosen = np.random.default_rng(a.seed).permutation(len(candidates))[: a.count]
    rows = [candidates[i] for i in chosen]
    policy_sha = digest(a.policy)
    controllers = {"robot": load_actor(a.policy)}
    for mode, path in [("smpl", a.smpl_adapter), ("vr", a.vr_adapter)]:
        for label in ("public", "aligned"):
            ctl = ModeController(controllers["robot"], mode)
            if label == "aligned":
                ck = torch.load(path, map_location="cpu", weights_only=True)
                if ck["mode"] != mode or ck["controller"] != policy_sha:
                    raise ValueError("Mismatched adapter")
                ctl.encoder.load_state_dict(ck["encoder"])
            controllers[mode + "_" + label] = ctl.eval()
    planner = None
    if a.headset or a.headset_only:
        from pm01.planner import Planner

        planner = Planner(a.planner)
        controllers["vr_headset"] = controllers["vr_aligned"]
        if a.headset_only:
            controllers = {"vr_headset": controllers["vr_headset"]}
    clipdict = {r["key"]: data[r["key"]] for r in rows}
    with tempfile.TemporaryDirectory() as tmp:
        refs = build_references(cfg, Path(tmp), clipdict)
    nominal = sdk.kd.copy()
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    cases = []
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with wandb.init(
        project=a.project,
        name="pm01-multimodal-validation",
        dir=str(a.output.parent),
        mode="disabled" if a.no_wandb else "online",
    ) as run:
        for row in rows:
            key = row["key"]
            q = load_csv(a.bones / row["source"], names)[0]
            vr = vr_from_g1(q, g)
            joint, root = human_recording(a.smpl_dir / (key + ".pkl"))
            n = len(refs[key]["dof_pos"])
            if n == 500 and min(len(q), len(joint)) >= 500:
                vr = vr_from_g1(q[:n], g)
                joint, root = joint[:n], root[:n]
            elif max(abs(n - size) for size in (len(q), len(joint))) > 2:
                raise ValueError("Unpaired or misaligned input")
            packets = {"smpl": dict(local_joints=joint, root_wxyz=root), "vr": vr}
            if planner is not None:
                from pm01.vr_legs import tracker_packets

                packets["vr_headset"] = tracker_packets(q[: len(vr["position"])], vr, planner)
            for name, ctl in controllers.items():
                agent = (
                    ctl
                    if name == "robot"
                    else Replay(
                        ctl,
                        name.split("_")[0],
                        packets[name if name == "vr_headset" else name.split("_")[0]],
                    )
                )
                for damping, kd in [("nominal", nominal), ("sdk", nominal.clip(*clamp))]:
                    sdk.kd = kd
                    for delay in (0, 20, 40):
                        with torch.inference_mode():
                            result = simulate(sdk, cfg, agent, refs[key], delay // 20)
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
        summary = {}
        for name in controllers:
            by = [r for r in cases if r["mode"] == name]
            summary[name] = dict(
                completed=sum(r["completed"] for r in by),
                conditions=len(by),
                mean_s=float(np.mean([r["survival_s"] for r in by])),
            )
            run.summary.update({name + "/" + k: v for k, v in summary[name].items()})
        write(
            a.output,
            dict(
                cases=cases,
                summary=summary,
                validation_seed=a.seed,
                independent_test_used=False,
                policy_sha256=policy_sha,
                virtual_vr=True,
                vr_lower_body="source G1 leg reference",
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
        "smpl-dir",
        "smpl-adapter",
        "vr-adapter",
        "output",
    ):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--sdk", type=Path)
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
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    a = p.parse_args()
    if a.count < 1:
        p.error("count must be positive")
    os.environ["PM01_WORK"] = str(a.work.resolve())
    if a.sdk:
        os.environ["PM01_SDK"] = str(a.sdk.resolve())
    run(a)


if __name__ == "__main__":
    main()
