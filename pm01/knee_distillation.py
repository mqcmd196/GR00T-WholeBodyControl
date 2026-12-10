"""Distill a stationary knee-rise teacher into the common SONIC decoder in Isaac Lab."""

import argparse
from copy import deepcopy
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

from pm01.paths import digest, read, write

STEPS = (100, 200, 400, 600)
SEED = 712049
LR = 3e-5
RUN_KEY = "pm01_native_running_stride"


class KneeLabels(nn.Module):
    """Use the specialist for the selected recordings and the parent SONIC elsewhere."""

    max_rollout_history = 1

    def __init__(self, command, keys, teacher, parent):
        super().__init__()
        names = list(command.motion_lib.curr_motion_keys)
        if not keys or not keys < set(names) or len(names) != len(set(names)):
            raise ValueError("Expected distinct knee and retention recordings")
        self.command = command
        self.teacher = teacher
        self.parent = parent
        self.register_buffer("is_knee", torch.tensor([name in keys for name in names]))
        self.register_buffer("frames", torch.zeros(len(names), dtype=torch.long))

    def forward(self, state):
        ids = self.command.motion_ids
        self.frames.scatter_add_(0, ids.long(), torch.ones_like(ids, dtype=torch.long))
        return torch.where(self.is_knee[ids][:, None, None], self.teacher(state), self.parent(state))


def include_running_reference(work, packed, data, rows, knee, resets):
    import joblib
    from pm01.native_run_command import load_reference
    from pm01.paths import SDK
    from pm01.run_stride import extend

    key = RUN_KEY
    if key in data:
        raise ValueError(f"Training library already contains {key}")
    item, _, _ = load_reference(packed, SDK, 9.0)
    item, stride = extend(item, 30.0)
    mass = sum(r["weight"] for r in rows if r["key"] not in knee) * 0.20
    records = [dict(r, weight=r["weight"] if r["key"] in knee else 0.80 * r["weight"]) for r in rows]
    records.append(dict(key=key, weight=mass, group="parent_running", split="train", source_sha256=digest(packed)))
    path = work / "data/train.pkl"
    joblib.dump({**data, key: item}, path)
    write(work / "data/manifest.json", dict(clips=records))
    write(work / "floor_resets.json", dict(resets, source_manifest=digest(path)))
    write(
        work / "running_reference.json",
        dict(key=key, source_sha256=digest(packed), weight=mass, frames=len(item["dof"]), stride=stride),
    )


def grouped_counts(per_motion, knee_keys):
    """Pool ordinary references in the first bin and preserve each knee reference in order."""
    ordinary = sum(count for key, count in per_motion.items() if key not in knee_keys)
    return [ordinary, *(per_motion[key] for key in sorted(knee_keys))]


def floor_label_keys(panel, data):
    """Match caller-supplied floor demonstrations to the actual teacher training motions."""
    import joblib

    selected = set()
    fields = ("fps", "dof", "root_rot", "root_trans_offset", "pose_aa")
    for row in panel:
        key = row["key"]
        path = Path(row["path"])
        if (
            row["split"] != "train"
            or row["family"] != "floor"
            or key in selected
            or key not in data
            or digest(path) != row["sha256"]
        ):
            raise ValueError(f"Unmatched floor training reference: {key}")
        loaded = joblib.load(path)
        reference = loaded if "fps" in loaded else loaded[key]
        if any(not np.array_equal(reference[name], data[key][name]) for name in fields):
            raise ValueError(f"Teacher training motion differs from SDK reference: {key}")
        selected.add(key)
    return selected


def prepare(source, teacher, sonic, out, run_id, retain_run=None, balance_groups=False, specialist_panel=None):
    import joblib

    from pm01.modalities import load_actor

    source = source.resolve(strict=True)
    if out.exists() or not run_id or "/" in run_id:
        raise ValueError("Use a fresh output directory and a distinct W&B run ID")
    if balance_groups and not retain_run:
        raise ValueError("Balancing knee, ordinary and running labels requires a running reference")
    state = torch.load(teacher, map_location="cpu", weights_only=True, mmap=True)
    step = state["updates"]
    if step < 1 or digest(teacher) != digest(source / "teacher" / f"update-{step}.pt"):
        raise ValueError("The chosen teacher must be a saved update from this training run")
    load_actor(teacher, student=False)
    load_actor(sonic)
    rows = read(source / "data/manifest.json")["clips"]
    data = joblib.load(source / "data/train.pkl", mmap_mode="r")
    if specialist_panel is None:
        panel = read(source / "knee-training-panel.json")["motions"]
        selected = {r["key"] for r in rows if r["group"] == "supported_knee"}
    else:
        if balance_groups:
            raise ValueError("The knee/ordinary/run loss split requires the supported-knee training group")
        panel = read(specialist_panel)["motions"]
        selected = floor_label_keys(panel, data)
    resets = read(source / "floor_resets.json")
    if (
        not selected
        or selected != {r["key"] for r in panel}
        or not selected < set(data)
        or set(data) != {r["key"] for r in rows}
        or len(rows) != len(data)
        or any(r["split"] != "train" for r in rows + panel)
        or not np.isclose(sum(r["weight"] for r in rows), 1)
        or any(r["weight"] <= 0 for r in rows)
        or resets["source_manifest"] != digest(source / "data/train.pkl")
        or any(resets["phases"][k] != [0] for k in selected)
    ):
        raise ValueError("Knee labels, reset phases and the weighted training catalog must agree")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp) / "ready"
        for name in ("data", "inputs", "distill"):
            (work / name).mkdir(parents=True)
        for name in ("assets", "sources"):
            (work / name).symlink_to((source / name).resolve(strict=True), target_is_directory=True)
        files = {
            "inputs/teacher.pt": teacher,
            "inputs/sonic.pt": sonic,
            "distill/train.yaml": source / "teacher/train.yaml",
            **{
                key: source / key
                for key in ("data/train.pkl", "data/manifest.json", "floor_resets.json", "contact.json")
            },
        }
        if specialist_panel is not None:
            files["specialist-panel.json"] = specialist_panel
        for name, src in files.items():
            shutil.copyfile(src, work / name)
        inputs = list(files)
        if retain_run:
            include_running_reference(work, retain_run, data, rows, selected, resets)
            inputs.append("running_reference.json")
        label_field = "knee_keys" if specialist_panel is None else "specialist_keys"
        write(
            work / "knee_distillation.json",
            dict(
                inputs={k: digest(work / k) for k in inputs},
                **{label_field: sorted(selected)},
                **({"loss_groups": ["ordinary", "knee", "run"]} if balance_groups else {}),
                source_update=step,
                steps=STEPS,
                seed=SEED,
                learning_rate=LR,
                run_id=run_id,
            ),
        )
        work.rename(out)


def verify(work, *, completed=False):
    work = work.resolve(strict=True)
    stage = work / "distill"
    if Path(os.environ["PM01_WORK"]).resolve() != work or Path(os.environ["PM01_STAGE_DIR"]).resolve() != stage:
        raise ValueError("The requested work directory must own both the training data and output stage")
    plan = read(work / "knee_distillation.json")
    if any(digest(work / name) != sha for name, sha in plan["inputs"].items()):
        raise ValueError("Prepared knee distillation inputs changed")
    cfg = OmegaConf.load(stage / "train.yaml")
    if (
        Path(cfg.experiment_dir).resolve() != stage
        or Path(cfg.manager_env.commands.motion.motion_lib_cfg.motion_file).resolve() != work / "data/train.pkl"
    ):
        raise ValueError("Isaac configuration points outside the prepared stage")
    if completed:
        marker = read(stage / "complete.json")
        if marker["updates"] != STEPS[-1] or marker["wandb_url"].rstrip("/").split("/")[-1] != plan["run_id"]:
            raise ValueError("Unexpected completion or W&B run")
        if any(digest(stage / f"update-{n}.pt") != marker["checkpoints"][str(n)] for n in STEPS):
            raise ValueError("Incorrect checkpoint digest")
        if digest(stage / "last.pt") != marker["checkpoints"][str(STEPS[-1])]:
            raise ValueError("Mismatched final checkpoint")
    elif set(p.name for p in stage.iterdir()) != {"train.yaml"}:
        raise FileExistsError("Knee distillation needs its own unused output stage")
    return cfg, plan


def train(work):
    import wandb

    from pm01.distill import create_imitation_env
    from pm01.learning import save
    from pm01.modalities import load_actor
    from pm01.models import pack_reference_tokenizer
    from pm01.sonic_action_imitation import train_rollout
    from pm01.stationary_floor_sampling import StationaryFloorStarts
    from pm01.walk_sampling import install_counts

    cfg, plan = verify(work)
    cfg.seed = plan["seed"]
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    env = create_imitation_env(cfg)
    stage = work / "distill"
    command = env.motion_command
    device = command.motion_ids.device
    keys = list(command.motion_lib.curr_motion_keys)
    label_field = "specialist_keys" if "specialist_keys" in plan else "knee_keys"
    selected_keys = set(plan[label_field])
    reset_spec = read(work / "floor_resets.json")
    lengths = command.motion_lib.get_motion_num_steps(torch.arange(len(keys), device=device))
    rest = StationaryFloorStarts(keys, lengths.tolist(), reset_spec["phases"], reset_spec["probability"], device)
    command.stationary_start_sampler = rest
    counts = install_counts(env, keys)
    student = load_actor(work / "inputs/sonic.pt").to(device).requires_grad_(False).eval()
    frozen = deepcopy(student).requires_grad_(False).eval()
    specialist = load_actor(work / "inputs/teacher.pt", student=False).to(device)
    labels = KneeLabels(command, selected_keys, specialist, frozen).to(device).requires_grad_(False).eval()
    loss_options = {}
    loss_totals = {}
    if "loss_groups" in plan:
        rows = read(work / "data/manifest.json")["clips"]
        group_by_key = {key: 1 if key in selected_keys else 2 if key == RUN_KEY else 0 for key in keys}
        by_id = torch.tensor([group_by_key[key] for key in keys], device=device)
        mass = [sum(r["weight"] for r in rows if group_by_key[r["key"]] == i) for i in range(3)]
        if plan["loss_groups"] != ["ordinary", "knee", "run"] or min(mass) <= 0 or not np.isclose(sum(mass), 1):
            raise ValueError("Invalid three-group imitation objective")
        loss_options = dict(
            group_ids=lambda: by_id[command.motion_ids.long()],
            group_mass=torch.tensor(mass, dtype=torch.float32, device=device),
        )
        loss_totals = {name: dict(frames=0, weight_sum=0.0) for name in plan["loss_groups"]}
    decoder = student.actor_module.decoders["g1_dyn"].module
    for layer in (decoder[-3], decoder[-1]):
        if not isinstance(layer, nn.Linear):
            raise ValueError("Expected linear layers at the decoder output")
        layer.requires_grad_(True)
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=plan["learning_rate"])
    parent = torch.load(work / "inputs/sonic.pt", map_location="cpu", weights_only=True, mmap=True)
    # Preserve the calibrated arm correction and the ordinary inference checkpoint format.
    raw = student.actor if "arm_tracking" in parent else student
    obs = env.reset(flatten_dict_obs=False)
    nenv = env.env.num_envs
    if pack_reference_tokenizer(obs["tokenizer"]).shape != (nenv, 631) or obs["actor_obs"].shape != (nenv, 780):
        raise ValueError("Unexpected Isaac SONIC observations")
    teacher_envs = torch.ones(nenv, device=device, dtype=torch.bool)
    hashes = {}
    with wandb.init(
        project=cfg.project_name,
        group="pm01-floor-distill" if "specialist_keys" in plan else "pm01-knee-distill",
        id=plan["run_id"],
        resume="never",
        dir=str(stage),
        config=plan,
    ) as run:
        for step in range(1, STEPS[-1] + 1):
            prob = 0.9 * max(0.0, 1 - (step - 1) / (0.8 * STEPS[-1]))
            obs, teacher_envs, metrics = train_rollout(
                env,
                labels,
                student,
                opt,
                obs,
                teacher_envs,
                teacher_probability=prob,
                pack_tokenizer=pack_reference_tokenizer,
                teacher_pelvis=specialist.actor_module.measured_pelvis,
                teacher_contact=specialist.actor_module.contact_loads,
                **loss_options,
            )
            run.log(dict(update=step, **metrics))
            for i, totals in enumerate(loss_totals.values()):
                totals["frames"] += metrics[f"group_{i}_frames"]
                totals["weight_sum"] += metrics[f"group_{i}_loss_share"] * metrics["labeled_states"]
            if step == 1 or step in STEPS:
                frames = labels.frames.tolist()
                by_key = dict(zip(keys, frames, strict=True))
                draw_counts, action_counts = counts.tolist()
                draws_by_key = dict(zip(sorted(keys), draw_counts[1:], strict=True))
                actions_by_key = dict(zip(sorted(keys), action_counts[1:], strict=True))
                if (
                    draw_counts[0]
                    or action_counts[0]
                    or sum(frames) != step * 24 * nenv
                    or by_key != actions_by_key
                ):
                    raise RuntimeError("Expert labels do not match the actual motion at the control tick")
                if not rest.verified or not int(rest.counts.sum()):
                    raise RuntimeError("No physically verified stationary resets")
                activity = dict(
                    update=step,
                    keys=sorted(selected_keys),
                    draws=grouped_counts(draws_by_key, selected_keys),
                    frames=grouped_counts(by_key, selected_keys),
                    motion_draws=draws_by_key,
                    label_frames=by_key,
                    stationary_keys=keys,
                    stationary_counts=rest.counts.tolist(),
                    physics=rest.verified,
                )
                if loss_totals:
                    actual_groups = [sum(v for k, v in by_key.items() if group_by_key[k] == i) for i in range(3)]
                    if actual_groups != [t["frames"] for t in loss_totals.values()]:
                        raise RuntimeError("Loss group assignments disagree with actual actuator frames")
                    activity["loss_groups"] = loss_totals
                write(stage / f"activity-{step}.json", activity)
                running_metrics = {}
                if RUN_KEY in by_key:
                    running_metrics = dict(running_frames=by_key[RUN_KEY], running_draws=draws_by_key[RUN_KEY])
                run.log(
                    dict(
                        update=step,
                        specialist_frames=sum(activity["frames"][1:]),
                        retention_frames=activity["frames"][0],
                        stationary_resets=int(rest.counts.sum()),
                        **running_metrics,
                    )
                )
                rest.check_next_write = True
            write(stage / "progress.json", dict(updates=step))
            if step in STEPS:
                path = stage / f"update-{step}.pt"
                save(path, {**parent, "policy": raw.state_dict(), "updates": step})
                hashes[str(step)] = digest(path)
        os.link(stage / f"update-{STEPS[-1]}.pt", stage / "last.pt")
        url = run.url
    write(stage / "complete.json", dict(updates=STEPS[-1], checkpoints=hashes, wandb_url=url))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    for name in ("source", "teacher", "sonic", "work"):
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument("--run-id", required=True)
    prep.add_argument(
        "--specialist-panel", type=Path,
        help="Use the direct teacher on these verified floor training recordings and the parent on the others",
    )
    prep.add_argument(
        "--retain-run", type=Path, help="Include the packed 2.2 m/s stride among frozen parent labels"
    )
    prep.add_argument(
        "--balance-groups",
        action="store_true",
        help="Weight each rollout loss by the training catalog masses of ordinary, knee and running motions",
    )
    check = sub.add_parser("verify")
    check.add_argument("--completed", action="store_true")
    check.add_argument("--work", type=Path, required=True)
    run = sub.add_parser("train")
    run.add_argument("--work", type=Path, required=True)
    a = parser.parse_args()
    if a.mode == "prepare":
        prepare(a.source, a.teacher, a.sonic, a.work, a.run_id, a.retain_run, a.balance_groups, a.specialist_panel)
    elif a.mode == "verify":
        verify(a.work, completed=a.completed)
    else:
        from isaaclab.app import AppLauncher

        sys.argv[1:] = []
        _launcher = AppLauncher(headless=True)
        try:
            train(a.work.resolve(strict=True))
        except BaseException:
            import traceback

            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
