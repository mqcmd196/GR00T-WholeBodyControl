"""Retarget training floor transitions and capture physically witnessed SONIC landings and rises in simulation."""

import argparse
import csv
from pathlib import Path
import tempfile

import joblib
import numpy as np
from omegaconf import OmegaConf
import torch

from pm01 import native_references
from pm01.contact_skills import ContactSDK, events
from pm01.evaluate import build_references, settings, simulate
from pm01.modalities import load_actor
from pm01.motions import lafan_clip
from pm01.multimotion_audit import MotionAudit
from pm01.paths import CONFIG, DATA, SDK, digest, read, write


def floor_windows(out):
    with (CONFIG / "motions.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    source_names = sorted({r["source"] for r in rows if r["split"] == "train" and "fallAndGetUp" in r["source"]})
    held = {r["source"] for r in rows if r["split"] != "train"}
    if not source_names or set(source_names) & held:
        raise ValueError("No disjoint training recordings for floor transitions")
    old = {r["key"] for r in rows}
    audit = MotionAudit()
    result = dict(inputs={}, accepted=[], excluded=[])
    for name in source_names:
        f = DATA / "raw" / name
        result["inputs"][name] = digest(f)
        lines = f.read_text().splitlines()
        i = next(i for i, line in enumerate(lines) if line.startswith("Frame Time")) + 1
        y = np.array([float(line.split()[1]) for line in lines[i:] if line.strip()])
        # Anchor windows on sustained rises, keeping different floor orientations across each recording.
        selected = []
        for start in range(0, len(y) - 302, 15):
            if y[start : start + 30].mean() > 48 or y[start + 245 : start + 300].min() < 80:
                continue
            if any(abs(start - last) < 95 for last in selected):
                continue
            selected.append(start)
        for start in selected:
            key = f"{f.stem}_floor50_{start}"
            if key in old:
                continue
            row = dict(
                key=key,
                source=name,
                start_frame=str(start),
                subject=name.split("subject")[-1].split(".")[0],
                split="train",
            )
            try:
                item = lafan_clip(row)
                geom = audit.check(item)
                z = item["root_trans_offset"][:, 2]
                if not geom["accepted"] or z[:45].min() > 0.45 or z[-25:].min() < 0.65:
                    raise ValueError(str(geom["rejection_reasons"]) + " or missing low/upright endpoint")
                path = out / (key + ".pkl")
                joblib.dump(item, path)
                result["accepted"].append(dict(**row, path=str(path), sha256=digest(path)))
            except ValueError as exc:
                result["excluded"].append(dict(**row, error=str(exc)))
            write(out / "progress.json", result)
    write(out / "complete.json", result)


def capture(policy, plan, windows, out, terminal_hold):
    torch.set_num_threads(1)
    records = [r for r in read(plan)["motions"] if r["split"] == "train"]
    records.extend(dict(**r, family="floor") for r in read(windows)["accepted"])
    lib = {}
    for r in records:
        f = Path(r["path"])
        if r["split"] != "train" or digest(f) != r["sha256"]:
            raise ValueError("Invalid training record " + r["key"])
        a = joblib.load(f)
        item = a if "fps" in a else a[r["key"]]
        if terminal_hold and r["family"] == "floor":
            # Allow the physical run to verify a complete stationary hold after the recorded rise.
            # This produces additional training data only. Comparison panels keep their original lengths.
            item = {
                k: np.concatenate([v, np.repeat(v[-1:], terminal_hold, axis=0)])
                if k in ("dof", "root_trans_offset", "root_rot", "pose_aa")
                else v
                for k, v in item.items()
            }
        lib[r["key"]] = item
    cfg = settings()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        refs = build_references(cfg, Path(temp), lib)

    class Recorder(ContactSDK):
        def errors(self, data, ref, t):
            self.poses.append(data.qpos.copy())
            return super().errors(data, ref, t)

    sdk = Recorder(cfg)
    native_references.audit = MotionAudit()
    sdk.kd = sdk.kd.clip(
        *OmegaConf.load(
            SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
        ).joint_override_converter_param.damping_clamp
    )
    actor = load_actor(policy)
    used = []
    reports = []
    for row in records:
        k = row["key"]
        ref = refs[k]
        family = row["family"]
        for delay in (20, 0, 40):
            sdk.observed = []
            sdk.poses = []
            with torch.inference_mode():
                simulate(sdk, cfg, actor, ref, delay // 20)
            p = np.array(sdk.poses)
            m = np.array(sdk.observed)
            stats = events(m)
            windows = []
            if family == "hop":
                for flight in stats["flights"]:
                    i = flight["start"]
                    j = i + flight["ticks"]
                    a = max(0, i - 60)
                    b = j + 50
                    if (
                        i - a >= 12
                        and flight["landed"]
                        and flight["ticks"] >= 2
                        and flight["peak_m"] >= 0.01
                        and b <= len(m)
                        and (m[j:b, 2] > 0.55).all()
                        and (m[j:b, 3] > 0.8).all()
                    ):
                        windows.append((a, b, flight["peak_m"]))
            else:
                low = np.flatnonzero(m[:, 2] < 0.42)
                stand = (m[:, 2] > 0.65) & (m[:, 3] > 0.85)
                for i in low[::5]:
                    stable = (
                        np.flatnonzero(np.convolve(stand[i:].astype(int), np.ones(40, int), "valid") == 40)
                        if len(stand) - i >= 40
                        else []
                    )
                    if len(stable) and stable[0] >= 15:
                        windows.append((i, i + int(stable[0]) + 40, m[i + int(stable[0]), 2] - m[i, 2]))
            accepted = []
            excluded = {}
            for a, b, metric in sorted(windows, key=lambda v: -v[2]):
                if any(min(b, end) - max(a, start) > 0 for start, end in accepted):
                    continue
                sample, corr = native_references.convert(p[a:b], sdk.m, True)
                quality = native_references.audit.check(sample)
                if not quality["accepted"]:
                    for reason in quality["rejection_reasons"]:
                        excluded[reason] = excluded.get(reason, 0) + 1
                    continue
                key = f"witness_{k}_{delay}ms_{a}_{b}"
                file = out / (key + ".pkl")
                joblib.dump(sample, file)
                accepted.append((a, b))
                used.append(
                    dict(
                        key=key,
                        path=str(file),
                        sha256=digest(file),
                        split="train",
                        family=family,
                        source_key=k,
                        source_hash=row["sha256"],
                        start=int(a),
                        end=int(b),
                        metric=float(metric),
                        geometry=quality,
                        conversion=corr,
                    )
                )
                if len(accepted) >= 2:
                    break
            reports.append(
                dict(
                    source=k,
                    family=family,
                    delay=delay,
                    frames=len(m),
                    accepted=len(accepted),
                    physical_windows=len(windows),
                    geometry_rejections=excluded,
                )
            )
            write(out / "progress.json", dict(accepted=used, results=reports))
    write(out / "complete.json", dict(accepted=used, results=reports, policy=digest(policy)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="stage", required=True)
    floor = subs.add_parser("floor-windows")
    capture_parser = subs.add_parser("capture")
    for pp in (floor, capture_parser):
        pp.add_argument("--output", type=Path, required=True)
    for name in ("policy", "plan", "windows"):
        capture_parser.add_argument("--" + name, type=Path, required=True)
    capture_parser.add_argument(
        "--terminal-hold-frames", type=int, default=0, choices=range(0, 101), metavar="0..100"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if (out / "complete.json").exists():
        raise FileExistsError(out / "complete.json")
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "floor-windows":
        floor_windows(out)
    else:
        capture(args.policy, args.plan, args.windows, out, args.terminal_hold_frames)
