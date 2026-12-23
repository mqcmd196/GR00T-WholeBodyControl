"""Start a separate SONIC student workspace from a validated Isaac teacher checkpoint."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import uuid

from pm01.teacher_segments import stage_marker
from pm01.verify_recipe import check_files, require
from pm01.verify_teacher_segment import scores


def check_selection(work, recipe):
    from pm01.paths import digest, read

    folder = work / "teacher"
    require(not (folder / "complete.json").exists(), "A selected teacher cannot also claim stage completion")
    require(digest(folder / "selection.json") == recipe["teacher_selection_sha256"], "Changed teacher selection")
    record = read(folder / "selection.json")
    step = recipe["settings"]["updates"]["teacher"]
    require(0 < step == record["selected"] <= record["trained"] <= record["target"], "Invalid teacher updates")
    require(record["checkpoint_sha256"] == digest(folder / "last.pt"), "Changed selected teacher weights")
    require(record["prepared_sha256"] == digest(work / "prepared.json"), "Changed selected teacher inputs")
    require(record["report_sha256"] == digest(folder / "validation.json"), "Changed teacher validation")
    require(record["drive_sha256"] == digest(work / "assets/sdk_drive.json"), "Changed SDK drive profile")
    return record


def branch(source, out, step, report):
    """Copy only the prepared inputs, chosen teacher and its provenance. Never mutate the parent."""
    from pm01.paths import digest, read, write
    from pm01.sources import G1_SHA

    source, out = source.resolve(), out.resolve()
    require(not out.exists() and not out.is_relative_to(source), "Use a fresh directory outside the parent")
    with (source / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        recipe = read(source / "recipe.json")
        settings = recipe["settings"]
        require(
            settings["backend"] == "isaac" and settings["g1_sha256"] == G1_SHA, "Expected an Isaac G1 transfer"
        )
        folder = source / "teacher"
        target = settings["updates"]["teacher"]
        trained = read(folder / "progress.json")["updates"]
        require(0 < step <= trained <= target, "Requested teacher update is outside training history")
        end = read(folder / stage_marker("teacher", trained, target))
        require(end["updates"] == trained, "Wrong teacher boundary")
        if trained < target:
            require(end["target"] == target and not (folder / "complete.json").exists(), "Wrong teacher target")
            require(end["checkpoint_sha256"] == digest(folder / "last.pt"), "Changed segment boundary")
        prepared = read(source / "prepared.json")
        check_files(
            source,
            prepared,
            {"data/train.pkl", "data/validation.pkl", "data/manifest.json", "assets/g1_policy.pt"},
        )
        chosen = folder / f"update-{step}.pt"
        report_hash = digest(report)
        data = read(report)
        require(data["independent_test_used"] is False, "Use a validation report")
        require(data["library_sha256"] == prepared["data/validation.pkl"], "Different validation library")
        require(data["teacher_sha256"] == digest(chosen), "Validation is for different teacher weights")
        clips = read(source / "data/manifest.json")["clips"]
        require(scores(clips, data["cases"])[0] == data["scores"]["teacher"], "Invalid teacher scores")
        import torch

        state = torch.load(chosen, map_location="cpu", weights_only=True, mmap=True)
        require(state["updates"] == step and state["scheduler"]["last_epoch"] == step, "Teacher update mismatch")
        require(all(state[k] for k in ("policy", "critic")), "Missing teacher state")
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as temp:
            dest = Path(temp) / "student"
            (dest / "teacher").mkdir(parents=True)
            (dest / "data").mkdir()
            shutil.copytree(source / "assets", dest / "assets")
            for name in prepared:
                if name.startswith("data/"):
                    shutil.copyfile(source / name, dest / name)
            check_files(dest, prepared, set(prepared))
            write(dest / "prepared.json", prepared)
            shutil.copyfile(chosen, dest / "teacher/last.pt")
            shutil.copyfile(report, dest / "teacher/validation.json")
            selection = dict(
                selected=step,
                trained=trained,
                target=target,
                source_group=recipe["group"],
                source_wandb=end["wandb_url"],
                validation_wandb=data["wandb"],
                report_name=report.name,
                report_sha256=report_hash,
                checkpoint_sha256=data["teacher_sha256"],
                prepared_sha256=digest(dest / "prepared.json"),
                drive_sha256=digest(source / "assets/sdk_drive.json"),
            )
            write(dest / "teacher/selection.json", selection)
            settings["updates"]["teacher"] = step
            child = dict(
                group="pm01-" + uuid.uuid4().hex[:12],
                settings=settings,
                teacher_selection_sha256=digest(dest / "teacher/selection.json"),
            )
            write(dest / "recipe.json", child)
            check_selection(dest, child)
            dest.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.environ["PM01_WORK"] = str(args.work.resolve())
    branch(args.work, args.out, args.update, args.report)


if __name__ == "__main__":
    main()
