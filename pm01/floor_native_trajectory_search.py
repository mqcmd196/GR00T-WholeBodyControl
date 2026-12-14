"""Search for physical motor demonstrations on a floor recording's original 50 Hz clock."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from pm01.evaluate import rot, settings
from pm01.floor_approach_command import loaded_hold
from pm01.floor_pose_transfer import PoseProbe
from pm01.floor_predictive_control import JOINTS
from pm01.floor_prefix_search import PrefixTeacher
from pm01.floor_stand_handoff import final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import loaded_regions
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

BOUND_RAD = 0.24
ROUNDS = 24
PAIRS = 10
CHECK_SEEDS = (5553311, 5553312)
DELAYS = (0, 40)


class SearchProbe(PoseProbe):
    def errors(self, data, ref, t):
        self.last_data = data
        self.last_tick = t
        return super().errors(data, ref, t)


def select(work, prefix, deep_panel):
    work = Path(work).resolve()
    teacher = digest(work / "teacher/update-2400.pt")
    prefix_audit = read(prefix / "audit.json")
    prior = prefix / "folds.partial.json"
    if (
        prefix_audit["eligible_for_validation"]
        or prefix_audit["independent_test_used"]
        or prefix_audit["inputs"].get(str(work / "teacher/update-2400.pt")) != teacher
        or prefix_audit["folds"] != digest(prior)
    ):
        raise ValueError("Expected the unsuccessful native-command trial with the same teacher")
    rows = {r["key"]: r for r in read(work / "lying-training-panel.json")["motions"]}
    family = {r["key"]: r for r in read(work / "achieved-panel.json")["motions"]}
    candidates = {group: [] for group in ("deep", "original", "additional")}
    report = read(work / "sdk/training-2400.json")
    if report["teacher"] != teacher or report["plan"] != digest(deep_panel) or report["split"] != "train":
        raise ValueError("Unexpected native training panel")
    train_rows = {r["key"]: r for r in read(deep_panel)["motions"] if r["split"] == "train"}
    for c in report["cases"]:
        key = c["clip"]
        if (
            key in rows
            and c["controller"] == "teacher"
            and c["start_frame"] == 0
            and c["seed"] == 0
            and c["delay_ms"] == 0
            and c["damping"] == "sdk"
            and c["first_failure"]
            and c["first_failure"]["robot_z"] < 0.30
            and loaded_regions(c)
        ):
            if train_rows[key]["sha256"] != rows[key]["sha256"]:
                raise ValueError("Training window changed")
            candidates["deep"].append((key, c, c["survival_s"]))
    for fold in read(prior)["folds"].values():
        for k, cases in fold["cases"]["native"].items():
            first = cases[0]
            if any(loaded_hold(c["parent"]) for c in cases) or not all(loaded_regions(c["parent"]) for c in cases):
                continue
            c = dict(**first["parent"], seed=first["seed"], delay_ms=first["delay_ms"])
            candidates[family[k]["cohort"]].append(
                (family[k]["parent_key"], c, min(x["parent"]["survival_s"] for x in cases))
            )
    people, recordings, selected = set(), set(), []
    for group, choices in candidates.items():
        count = 0
        for k, c, duration in sorted(choices, key=lambda x: (-x[2] / x[1]["source_ticks"], x[0])):
            row = rows[k]
            if row["split"] != "train":
                raise ValueError("Training sources only")
            if row["subject"] in people or row["source"] in recordings:
                continue
            people.add(row["subject"])
            recordings.add(row["source"])
            selected.append(
                dict(
                    **row,
                    study_group=group,
                    baseline_seed=c["seed"],
                    baseline_delay_ms=c["delay_ms"],
                    baseline={n: c[n] for n in ("survival_s", "first_failure", "source_recovered", "strict_hold")},
                )
            )
            count += 1
            if count == 2:
                break
        if count != 2:
            raise ValueError(f"Missing distinct training recordings in {group}")
    return selected


def task_direction(sdk, data, ref, tick, cols):
    """Linearize the measured task error at the failing pose with loaded floor points as anchors."""
    m = sdk.m
    goal = ref["root_pos_w"][tick]
    relative = rot(ref["root_quat_w"][tick]) * rot(data.xquat[sdk.base]).inv()
    inverse = relative.inv().as_quat()
    yaw = Rotation.from_rotvec([0, 0, 2 * np.arctan2(inverse[2], inverse[3])])
    anchor = data.xpos[sdk.base].copy()
    anchor[2] = goal[2]
    targets = yaw.apply(ref["body_pos_w"][tick, sdk.ee_ref] - goal) + anchor
    pos = np.empty((3, m.nv))
    ang = np.empty_like(pos)
    mujoco.mj_jacBody(m, data, pos, ang, sdk.base)
    matrices = [pos[2:].copy() / 0.15, ang.copy() / np.sqrt(0.2)]
    errors = [(goal[2:3] - data.xpos[sdk.base, 2]) / 0.15, relative.as_rotvec() / np.sqrt(0.2)]
    for i, body in enumerate(sdk.ee):
        mujoco.mj_jacBody(m, data, pos, None, body)
        sl = slice(None) if i < 2 else slice(2, None)
        scale = 0.2 if i < 2 else 0.15
        matrices.append(pos[sl].copy() / scale)
        errors.append((targets[i] - data.xpos[body])[sl] / scale)
    wrench = np.empty(6)
    for index, contact in enumerate(data.contact):
        if sdk.floor not in contact.geom or contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(m, data, index, wrench)
        if wrench[0] < 0.01 * sdk.weight_n:
            continue
        geom = contact.geom2 if contact.geom1 == sdk.floor else contact.geom1
        mujoco.mj_jac(m, data, pos, None, contact.pos, int(m.geom_bodyid[geom]))
        matrices.append(pos.copy() / 0.05)
        errors.append(np.zeros(3))
    dofs = np.r_[np.arange(6), sdk.dq[cols]]
    matrix = np.concatenate(matrices)[:, dofs]
    dx = np.linalg.solve(matrix.T @ matrix + np.eye(len(dofs)), matrix.T @ np.concatenate(errors))
    return np.clip(dx[6:], -BOUND_RAD, BOUND_RAD)


def local_windows(length, failed_tick):
    """Two smooth pulses in the original timeline, covering preparation and follow-through."""
    tick = np.arange(length)
    pivot = min(failed_tick, length - 1)
    centres = (max(0, pivot - 10), pivot + 2)
    widths = (18, 12)
    return (
        np.stack(
            [
                np.where(np.abs(tick - c) < h, 0.5 + 0.5 * np.cos(np.pi * (tick - c) / h), 0.0)
                for c, h in zip(centres, widths, strict=True)
            ],
            axis=1,
        )
        * np.clip((length - 1 - tick) / 5, 0, 1)[:, None]
    )


def rank(case, cfg):
    fail = case["first_failure"]
    excess = 0.0
    if fail:
        for name, error in fail["errors"].items():
            par = cfg.manager_env.terminations[name].params
            low = par.get("threshold_adaptive", False) and fail["smoothed_z"] < par.root_height_threshold
            excess = max(excess, error / (par.down_threshold if low else par.threshold))
    return int(loaded_hold(case)), round(case["survival_s"] * 50), case["upright_feet_only_ticks"], -excess


def optimize(sdk, cfg, actor, ref, seed, folder):
    end = len(ref["future"])
    full = final_pose_hold(ref)
    cols = [[name.split("_", 1)[1] for name in sdk.names].index(n) for n in JOINTS]

    def simulate_offsets(offsets, start=0, delay=0):
        actions = torch.as_tensor(offsets / sdk.scale, dtype=torch.float32)
        sdk.seed = start
        return measure_hold(sdk, cfg, PrefixTeacher(actor, end, actions), full, delay)

    offsets = np.zeros((end, 24))
    best = simulate_offsets(offsets)
    initial = best
    search = []
    rng = np.random.default_rng(seed)
    stagnant = 0
    for step in range(ROUNDS):
        if loaded_hold(best) or stagnant >= 6:
            break
        # The stored terminal SDK state must be from the currently chosen trajectory.
        replay = simulate_offsets(offsets)
        if replay != best:
            raise RuntimeError("Selected physical trajectory failed to reproduce")
        pivot = min(sdk.last_tick, end - 1)
        directive = task_direction(sdk, sdk.last_data, full, sdk.last_tick, cols)
        shape = local_windows(end, pivot)
        proposed = [np.stack([directive, directive])]
        for direction in rng.normal(size=(PAIRS, 2, len(cols))):
            delta = direction * (0.12 / np.abs(direction).max())
            proposed.extend([delta, -delta])

        def execute(delta):
            trial = offsets.copy()
            trial[:, cols] = np.clip(trial[:, cols] + shape @ delta, -BOUND_RAD, BOUND_RAD)
            return simulate_offsets(trial), trial

        scores = [execute(delta) for delta in proposed]
        order = sorted(range(len(scores)), key=lambda i: rank(scores[i][0], cfg), reverse=True)
        scores.append(execute(np.mean([proposed[i] for i in order[:4]], axis=0)))
        case, trial = max(scores, key=lambda result: rank(result[0], cfg))
        old = rank(best, cfg)
        if rank(case, cfg) > old:
            offsets, best = trial, case
        stagnant = 0 if rank(best, cfg)[:3] > old[:3] else stagnant + 1
        search.append(
            dict(
                round=step + 1,
                failed_tick=pivot,
                proposals=len(scores),
                chosen_rank=rank(best, cfg),
                max_offset_rad=float(np.abs(offsets).max()),
                first_failure=best["first_failure"],
            )
        )
        write(folder / "search-progress.json", dict(baseline=initial, rounds=search))
    path = folder / "offsets.npy"
    np.save(path, offsets, allow_pickle=False)
    checks = []
    for perturbed in CHECK_SEEDS:
        for delay in DELAYS:
            base = simulate_offsets(np.zeros_like(offsets), perturbed, delay)
            state = sdk.actual_initial.copy()
            corrected = simulate_offsets(offsets, perturbed, delay)
            np.testing.assert_array_equal(state, sdk.actual_initial)
            checks.append(dict(seed=perturbed, delay_ms=delay, baseline=base, candidate=corrected))
    return dict(
        baseline=initial,
        fit=best,
        rounds=search,
        offsets=digest(path),
        checks=checks,
        qualified=loaded_hold(best) and all(loaded_hold(c["candidate"]) for c in checks),
    )


@torch.inference_mode()
def run(work, prefix, deep_panel, output):
    torch.set_num_threads(1)
    work = Path(work).resolve()
    rows = select(work, prefix, deep_panel)
    ck = work / "teacher/update-2400.pt"
    inputs = dict(
        teacher=digest(ck),
        prefix=digest(prefix / "audit.json"),
        deep=digest(deep_panel),
        previous_cases=digest(prefix / "folds.partial.json"),
        native_cases=digest(work / "sdk/training-2400.json"),
    )
    protocol = dict(
        inputs=inputs,
        rows=rows,
        check_seeds=list(CHECK_SEEDS),
        delays=list(DELAYS),
        max_rounds=ROUNDS,
        bound_rad=BOUND_RAD,
        fit_seed=0,
        fit_delay_ms=0,
        no_progress_rounds=6,
        independent_test_used=False,
    )
    plan = output / "selection.json"
    if plan.exists() and read(plan) != protocol:
        raise ValueError("Search inputs or selection changed")
    write(plan, protocol)
    cfg = settings()
    sdk = SearchProbe(cfg)
    clamp = OmegaConf.load(
        SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml"
    ).joint_override_converter_param.damping_clamp
    sdk.kd = sdk.kd.clip(*clamp)
    actor = load_actor(ck, student=False)
    references = load_floor_references(cfg, rows)
    results = {}
    for i, row in enumerate(rows):
        key = row["key"]
        folder = output / key
        folder.mkdir(exist_ok=True)
        result_path = folder / "result.json"
        if result_path.exists():
            r = read(result_path)
            if r["selection"] != digest(plan) or r["offsets"] != digest(folder / "offsets.npy"):
                raise ValueError("Saved search result changed")
        else:
            ref = references[key]
            end = len(ref["future"])
            sdk.seed = row["baseline_seed"]
            control = measure_hold(
                sdk,
                cfg,
                PrefixTeacher(actor, end, torch.zeros(end, 24)),
                final_pose_hold(ref),
                row["baseline_delay_ms"],
            )
            if any(control[k] != v for k, v in row["baseline"].items()):
                raise RuntimeError(f"Raw native baseline mismatch for {key}")
            r = optimize(sdk, cfg, actor, ref, 555331 + i, folder)
            r["selection"] = digest(plan)
            write(result_path, r)
        results[key] = r
        write(output / "partial.json", dict(selection=digest(plan), results=results))
    accepted = [k for k, r in results.items() if r["qualified"]]
    gained = [k for k in accepted if not all(loaded_hold(c["baseline"]) for c in results[k]["checks"])]
    write(
        output / "audit.json",
        dict(
            selection=digest(plan),
            inputs=inputs,
            accepted=accepted,
            gained=gained,
            eligible_for_collection=len(gained) >= 2,
            partial=digest(output / "partial.json"),
            split="train",
            gpu_seconds=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("work", "prefix", "deep-panel", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    run(**vars(p.parse_args()))
