"""Replay only the prepared SDK stand-to-walk prefixes during student-only DAgger."""

import csv
import math

import torch

# pm01.evaluate.with_standing_start and standing_motion at 50 Hz.
HOLD = 100
WALK = 150


def training_entries(manifest, library, catalog):
    """Require the original train-only identities and the actual stationary prefix."""
    import numpy as np

    rows = {row["key"]: row for row in manifest["clips"] if row["split"] == "train"}
    held = {row["subject"] for row in manifest["clips"] if row["split"] == "validation"}
    if set(rows) != set(library) or held.intersection(r["subject"] for r in rows.values()):
        raise ValueError("Unexpected training library or validation subject overlap")
    entries = {}
    for key, row in rows.items():
        if int(row["start_frame"]) != -1:
            continue
        parent = catalog[row["source"]]
        if (
            key != "sdk_stand_then_" + parent["key"]
            or not parent["key"].startswith("walk")
            or parent["split"] not in ("train", "source")
            or parent["subject"] != row["subject"]
            or not math.isfinite(float(row["weight"]))
            or float(row["weight"]) <= 0
        ):
            raise ValueError(f"Invalid training origin for {key}")
        clip = library[key]
        n = len(clip["dof"])
        if clip["fps"] != 50 or n <= WALK or np.array_equal(clip["dof"][0], clip["dof"][WALK]):
            raise ValueError(f"Missing stand-to-walk transition in {key}")
        for name, width in (("dof", 24), ("root_trans_offset", 3), ("root_rot", 4)):
            value = clip[name]
            if value.shape != (n, width) or not np.isfinite(value).all() or not (value[:HOLD] == value[0]).all():
                raise ValueError(f"Invalid stationary prefix in {key}/{name}")
        entries[key] = dict(frames=n, subject=row["subject"], weight=float(row["weight"]))
    if not entries:
        raise ValueError("No SDK stand-to-walk training entries")
    return entries


def fork_spec(work, total, update, teacher_sha, replay):
    """Bind the tail to its original teacher, schedule, Adam state and prepared inputs."""
    import joblib

    from pm01.paths import CONFIG, digest, read
    from pm01.select_teacher import check_selection

    recipe = read(work / "recipe.json")
    settings = recipe["settings"]
    if total != settings["updates"]["distill"] or not max(1, int(0.8 * total)) <= update < total:
        raise ValueError("Fork only within the original student-only schedule")
    if "teacher_selection_sha256" in recipe:
        check_selection(work, recipe)
    if teacher_sha != digest(work / "teacher/last.pt"):
        raise ValueError("A fork must keep its original teacher")
    if settings["motion_index"] != digest(CONFIG / "motions.tsv"):
        raise ValueError("Training catalog changed")
    with (CONFIG / "motions.tsv").open() as stream:
        catalog = {r["key"]: r for r in csv.DictReader(stream, delimiter="\t")}
    entries = training_entries(
        read(work / "data/manifest.json"), joblib.load(work / "data/train.pkl", mmap_mode="r"), catalog
    )
    source = work / "distill" / f"update-{update}.pt"
    state = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    if state["updates"] != update or not state["policy"] or "entry_counts" in state:
        raise ValueError("Wrong parent student checkpoint")
    steps = {int(v["step"]) for v in state["optimizer"]["state"].values()}
    expected = update * math.ceil(settings["num_envs"] * 24 / 2048)
    if steps != {expected}:
        raise ValueError("AdamW update count does not match the parent student")
    return dict(
        update=update,
        checkpoint_sha256=digest(source),
        adam_steps=expected,
        stand_entry_replay=replay,
        keys=sorted(entries),
        entries=entries,
        hold_ticks=HOLD,
        walk_tick=WALK,
        teacher_control=False,
    )


class StandEntryReplay:
    """Count reset draws and actual teacher-labeled control frames separately."""

    columns = ("draws", "sampled_after_prefix", "zero_starts", "hold_frames", "transition_frames", "walk_frames")

    def __init__(self, command, fork, previous=None):
        self.command = command
        self.fork = fork
        self.keys = fork["keys"]
        self.replay = fork["stand_entry_replay"]
        keys = list(command.motion_lib.curr_motion_keys)
        if len(keys) != len(set(keys)) or set(self.keys) - set(keys):
            raise ValueError("Standing entries are missing or duplicated in the motion library")
        indices = {key: i for i, key in enumerate(self.keys, 1)}
        self.groups = torch.tensor([indices.get(k, 0) for k in keys], device=command.motion_ids.device)
        self.counts = self.groups.new_zeros((1 + len(self.keys), len(self.columns)))
        self.verified = []
        self.labels = 0
        if previous is not None:
            if previous["fork"] != fork:
                raise ValueError("Different student replay or fork checkpoint")
            self.counts.copy_(self.counts.new_tensor(previous["counts"]))
            self.labels = previous["labeled_states"]
            self.verified = list(previous["physx"])
        self.check_next_write = True

    def install(self):
        if self.command.use_adaptive_sampling or getattr(self.command, "stationary_start_sampler", None):
            raise ValueError("Entry replay requires the standard uniform motion-time sampler")
        self.command.stationary_start_sampler = self

    def sample(self, env_ids, motion_ids, times):
        """Called after the original random draws. Do not consume extra random numbers."""
        group = self.groups[motion_ids]
        selected = group != 0
        out = times.masked_fill(selected, 0) if self.replay else times
        ones = torch.ones_like(group)
        self.counts[:, 0].scatter_add_(0, group, ones)
        self.counts[:, 1].scatter_add_(0, group, (times >= WALK).long())
        self.counts[:, 2].scatter_add_(0, group, (out == 0).long())
        stationary = torch.as_tensor(env_ids, device=times.device)[selected] if self.replay else None
        return out, stationary

    def verify_write(self, robot, env_ids):
        """The tracking command zeroes root and joint speeds on just these resets."""
        if not self.check_next_write or not len(env_ids):
            return
        view = robot.root_physx_view
        root = view.get_root_velocities()[env_ids]
        joints = view.get_dof_velocities()[env_ids]
        if (
            not torch.isfinite(root).all()
            or not torch.isfinite(joints).all()
            or max(root.abs().max(), joints.abs().max()) > 1e-5
        ):
            raise RuntimeError("The first standing reset did not start at rest in PhysX")
        self.verified.append(
            dict(envs=len(env_ids), root_max=root.abs().max().item(), joints_max=joints.abs().max().item())
        )
        self.check_next_write = False

    def observe(self):
        """Record the motion cursor seen by the student before a physics step can reset it."""
        group = self.groups[self.command.motion_ids]
        tick = self.command.motion_start_time_steps + self.command.time_steps
        phase = (tick >= HOLD).long() + (tick >= WALK).long()
        self.counts.view(-1).scatter_add_(0, group * len(self.columns) + 3 + phase, torch.ones_like(group))

    def metrics(self, step):
        if step["teacher_control_fraction"] != 0:
            raise RuntimeError("The fixed teacher unexpectedly controlled the student-only rollout")
        size = step["labeled_states"]
        self.labels += size
        totals = self.counts[1:].sum(0).tolist()
        return dict(
            teacher_control_frames=0,
            student_control_frames=size,
            **{"entry_" + key: count for key, count in zip(self.columns, totals, strict=True)},
        )

    def snapshot(self, update, envs):
        counts = self.counts.tolist()
        clips = {
            key: dict(zip(self.columns, row, strict=True)) for key, row in zip(self.keys, counts[1:], strict=True)
        }
        if (update - self.fork["update"]) * envs * 24 != self.labels or sum(
            sum(row[3:]) for row in counts
        ) != self.labels:
            raise RuntimeError("Action frame counts disagree with the student labels")
        if self.replay and (not self.verified or any(r["zero_starts"] != r["draws"] for r in clips.values())):
            raise RuntimeError("Missing stationary reset or PhysX verification")
        return dict(
            fork=self.fork,
            updates=update,
            clips=clips,
            counts=counts,
            physx=self.verified,
            labeled_states=self.labels,
            teacher_control_frames=0,
            student_control_frames=self.labels,
            all_draws=sum(r[0] for r in counts),
            other_frames=sum(counts[0][3:]),
        )
