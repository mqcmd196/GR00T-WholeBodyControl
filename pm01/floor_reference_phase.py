"""Match a physically achieved floor reference to a requested motion, scoring the original clock."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_approach_command import loaded_hold
from pm01.floor_pose_transfer import PoseProbe, align_reference
from pm01.floor_stand_handoff import HOLD_TICKS, StandHandoff, final_pose_hold, hold_metrics
from pm01.floor_start_probe import load_floor_references
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write


def phase_path(cost):
    """Match endpoints with local slopes 1/2, 1 and 2 on the normalized clock."""
    n = len(cost)
    if cost.shape != (n, n) or n < 2 or not np.isfinite(cost).all() or (cost < 0).any():
        raise ValueError("Expected a finite nonnegative square pose cost")
    distance = np.full((n, n), np.inf)
    choice = np.zeros((n, n), np.int8)
    distance[0, 0] = cost[0, 0]
    for i in range(1, n):
        candidates = np.full((3, n), np.inf)
        candidates[0, 1:] = distance[i - 1, :-1]
        candidates[1, 2:] = distance[i - 1, :-2]
        if i >= 2:
            # The two-tick move also pays for the intermediate native frame.
            candidates[2, 1:] = distance[i - 2, :-1] + (cost[i - 1, :-1] + cost[i - 1, 1:]) / 2
        choice[i] = np.argmin(candidates, axis=0)
        distance[i] = np.min(candidates, axis=0) + cost[i]
    phase = np.empty(n)
    i = j = n - 1
    while i:
        phase[i] = j
        move = choice[i, j]
        if move == 2:
            phase[i - 1] = j - 0.5
        i -= 2 if move == 2 else 1
        j -= 2 if move == 1 else 1
    assert j == 0
    phase[0] = 0
    return phase, float(distance[-1, -1] / n)


def pose_cost(native, achieved, ee, terms):
    """Largest normalized SDK tracking error for each pair of reference poses."""
    n, m = len(native["dof_pos"]), len(achieved["dof_pos"])
    grid = np.rint(np.linspace(0, m - 1, n)).astype(int)
    root = achieved["root_pos_w"][grid].astype(np.float64)
    distal = achieved["body_pos_w"][grid][:, ee].astype(np.float64)
    quat = achieved["root_quat_w"][grid].astype(np.float64)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    cost = []
    smooth = float(native["root_pos_w"][0, 2])
    for i, (target, q) in enumerate(zip(native["root_pos_w"], native["root_quat_w"], strict=True)):
        smooth = 0.9 * smooth + 0.1 * target[2]
        q = q.astype(np.float64) / np.linalg.norm(q.astype(np.float64))
        dot = np.clip(quat @ q, -1, 1)
        # Z twist of achieved rotation times inverse requested rotation, as in SDKWalk.errors.
        z = quat @ np.array([-q[3], -q[2], q[1], q[0]])
        yaw = 2 * np.arctan2(z, dot)
        local = native["body_pos_w"][i, ee] - target
        feet = np.empty((n, 2, 3))
        feet[:, :, 0] = (
            root[:, 0, None] + np.cos(yaw)[:, None] * local[:2, 0] - np.sin(yaw)[:, None] * local[:2, 1]
        )
        feet[:, :, 1] = (
            root[:, 1, None] + np.sin(yaw)[:, None] * local[:2, 0] + np.cos(yaw)[:, None] * local[:2, 1]
        )
        feet[:, :, 2] = native["body_pos_w"][i, ee[:2], 2]
        errors = dict(
            anchor_pos=np.abs(root[:, 2] - target[2]),
            anchor_ori_full=(2 * np.arccos(np.abs(dot))) ** 2,
            ee_body_pos=np.max(np.abs(distal[:, :, 2] - native["body_pos_w"][i, ee, 2]), axis=1),
            foot_pos_xyz=np.max(np.linalg.norm(feet - distal[:, :2], axis=-1), axis=1),
        )
        ratios = []
        for name, error in errors.items():
            params = terms[name].params
            low = params.get("threshold_adaptive", False) and smooth < params.root_height_threshold
            ratios.append(error / (params.down_threshold if low else params.threshold))
        cost.append(np.max(ratios, axis=0))
    return np.array(cost)


def eligible_bank(bank, original, added, previous):
    """Exclude both generations of donor ancestry and require prior physical holds on four starts."""
    evidence = {}
    for fold in previous["folds"].values():
        evidence.update(fold["cases"]["achieved"])
    candidates = {}
    for row in bank:
        key = row["key"]
        if row["cohort"] == "original":
            chain = [original[key]]
        elif row["cohort"] == "additional":
            entry = added[key]
            parent = original[entry["donor"]]
            if entry["donor_source"] != parent["source"] or entry["donor_subject"] != parent["subject"]:
                raise ValueError("Transferred donor ancestry does not match its original recording")
            chain = [entry, parent]
        else:
            raise ValueError("Unknown achieved-reference cohort")
        if (
            row["split"] != "train"
            or any(item["split"] != "train" for item in chain)
            or any(
                chain[0][field] != row[field] for field in ("key", "sha256", "source", "subject", "donor_source")
            )
            or chain[0]["target"] != row["parent_key"]
        ):
            raise ValueError("Unverified training ancestry")
        people = sorted({r[field] for r in chain for field in ("subject", "donor_subject")})
        sources = sorted({r[field] for r in chain for field in ("source", "donor_source")})
        cases = evidence[key]
        if len(cases) != 4 or {(c["seed"], c["delay_ms"]) for c in cases} != {
            (seed, ms) for seed in (552521, 552522) for ms in (0, 40)
        }:
            raise ValueError("Incomplete achieved controls")
        if all(loaded_hold(c["parent"]) for c in cases):
            candidates[key] = dict(people=people, sources=sources)
    return candidates


class CommandProbe(PoseProbe):
    def observations(self, data, ref, t, previous, hist):
        # The physical reset, EMA, errors and hold boundary use the original native timeline.
        return super().observations(data, self.command, self.clock[t], previous, hist)


def run_case(sdk, cfg, actor, native, command, clock, seed, delay_ms):
    n = len(native["future"])
    m = len(command["future"])
    clock = np.asarray(clock)
    if clock.shape != (n,) or clock[0] != 0 or clock[-1] != m - 1 or np.any(np.diff(clock) < 0):
        raise ValueError("Invalid source clock")
    sdk.seed = seed
    sdk.command = final_pose_hold(command)
    sdk.clock = np.r_[clock, m + np.arange(HOLD_TICKS)]
    controller = StandHandoff(actor, None, n)
    out = simulate(sdk, cfg, controller, final_pose_hold(native), delay_ms // 20, observe_after_failure=True)
    physical = hold_metrics(sdk, controller, True)
    return dict(
        survival_s=out["survival_s"],
        first_failure=out["first_failure"],
        hold=physical,
        task_hold=loaded_hold(physical),
        native_hold=bool(out["completed"] and loaded_hold(physical)),
    )


def evaluate_gate(results, method, metric, controls):
    def robust(cases, name):
        return all(c[name][metric] for c in cases)

    # Gains require four successful cases. A single lost control case vetoes promotion.
    gains, losses = [], []
    for key, r in results.items():
        checks = r["checks"]
        if len(checks) != 4 or len({(c["seed"], c["delay_ms"]) for c in checks}) != 4:
            raise ValueError("Expected four paired cases per person")
        if robust(checks, method) and all(not robust(checks, c) for c in controls):
            gains.append(key)
        if any(c[name][metric] and not c[method][metric] for c in checks for name in controls):
            losses.append(key)
    return dict(gains=gains, losses=losses, eligible=len(gains) >= 2 and not losses)


def choose_command(row, refs, donors, sdk, cfg):
    """Use reference geometry and donor ancestry before executing either clock."""
    native = refs[row["key"]]
    n = len(native["future"])
    options = {}
    for donor, ancestry in donors.items():
        if row["subject"] in ancestry["people"] or row["source"] in ancestry["sources"]:
            continue
        aligned, _ = align_reference(refs[donor], native)
        cost = pose_cost(native, aligned, sdk.ee_ref, cfg.manager_env.terminations)
        path, score = phase_path(cost)
        m = len(aligned["future"])
        clock = np.rint(path * (m - 1) / (n - 1)).astype(int)
        options[donor] = dict(score=score, clock=clock.tolist())
    if not options:
        raise ValueError("No training donor outside all people in this lineage")
    selected = min(options, key=lambda k: (options[k]["score"], k))
    cmd, _ = align_reference(refs[selected], native)
    linear = np.rint(np.linspace(0, len(cmd["future"]) - 1, n)).astype(int)
    return selected, cmd, linear, options[selected]["clock"], {k: o["score"] for k, o in options.items()}


@torch.inference_mode()
def run(work, prior, prefix, original_capture, added_capture, output):
    torch.set_num_threads(1)
    panel = read(prior / "selection.json")
    audit = read(prior / "audit.json")
    previous = read(prior / "partial.json")["results"]
    ck = work / "teacher/update-2400.pt"
    prefix_audit = read(prefix / "audit.json")
    if (
        audit["eligible_for_collection"]
        or audit["split"] != "train"
        or audit["independent_test_used"]
        or audit["selection"] != digest(prior / "selection.json")
        or audit["partial"] != digest(prior / "partial.json")
        or audit["inputs"]["teacher"] != digest(ck)
        or audit["inputs"]["prefix"] != digest(prefix / "audit.json")
        or prefix_audit["folds"] != digest(prefix / "folds.partial.json")
    ):
        raise ValueError("Expected verified unsuccessful six-recording search on this teacher")
    bank = read(work / "achieved-panel.json")["motions"]
    donors = eligible_bank(
        bank,
        read(original_capture)["records"],
        read(added_capture)["records"],
        read(prefix / "folds.partial.json"),
    )
    rows = panel["rows"]
    if len(rows) != 6 or len({r["subject"] for r in rows}) != 6 or any(r["split"] != "train" for r in rows):
        raise ValueError("Expected six distinct training people")
    files = dict(
        teacher=ck,
        prior=prior / "audit.json",
        prefix=prefix / "audit.json",
        original=original_capture,
        additional=added_capture,
        bank=work / "achieved-panel.json",
    )
    protocol = dict(
        inputs={name: digest(path) for name, path in files.items()},
        targets=[r["key"] for r in rows],
        qualified_donors=donors,
        seeds=panel["check_seeds"],
        delays=panel["delays"],
        independent_test_used=False,
    )
    out = output / "plan.json"
    if out.exists() and read(out) != protocol:
        raise ValueError("Input selection changed")
    write(out, protocol)
    cfg = settings()
    sdk = CommandProbe(cfg)
    drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
    sdk.kd = sdk.kd.clip(*drive.joint_override_converter_param.damping_clamp)
    refs = load_floor_references(cfg, rows + [r for r in bank if r["key"] in donors])
    actor = load_actor(ck, student=False)
    results = {}
    for row in rows:
        key = row["key"]
        dest = output / key / "case.json"
        if dest.exists():
            item = read(dest)
            if item["plan"] != digest(out):
                raise ValueError("Stored case belongs to a different protocol")
        else:
            native = refs[key]
            n = len(native["future"])
            selected, cmd, linear, warped, scores = choose_command(row, refs, donors, sdk, cfg)
            checks = []
            for prev in previous[key]["checks"]:
                seed = prev["seed"]
                ms = prev["delay_ms"]
                base = run_case(sdk, cfg, actor, native, native, np.arange(n), seed, ms)
                state = sdk.actual_initial.copy()
                if (
                    base["first_failure"] != prev["baseline"]["first_failure"]
                    or base["survival_s"] != prev["baseline"]["survival_s"]
                    or base["native_hold"] != loaded_hold(prev["baseline"])
                ):
                    raise ValueError("Original native control did not reproduce")
                sample = dict(seed=seed, delay_ms=ms, baseline=base)
                for name, clock in (("linear", linear), ("matched", warped)):
                    sample[name] = run_case(sdk, cfg, actor, native, cmd, clock, seed, ms)
                    np.testing.assert_array_equal(sdk.actual_initial, state)
                checks.append(sample)
            item = dict(
                plan=digest(out),
                subject=row["subject"],
                group=row["study_group"],
                donor=selected,
                candidate_scores=scores,
                matched_clock=warped,
                linear_clock=linear.tolist(),
                checks=checks,
            )
            write(dest, item)
        results[key] = item
        write(output / "partial.json", dict(plan=digest(out), results=results))
    gates = {
        metric: {
            method: evaluate_gate(results, method, metric, controls)
            for method, controls in (("linear", ["baseline"]), ("matched", ["baseline", "linear"]))
        }
        for metric in ("task_hold", "native_hold")
    }
    write(
        output / "audit.json",
        dict(
            gates=gates,
            plan=digest(out),
            partial=digest(output / "partial.json"),
            split="train",
            allocated_gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "prior", "prefix", "original-capture", "added-capture", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
