"""Prepare a comparable floor teacher from a completed run and its verified training starts."""

import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from pm01.paths import digest, read, write


def copy_floor_teacher_inputs(parent, stage):
    """Copy immutable training and evaluation inputs into a fresh matched trial."""
    (stage / "teacher").mkdir(parents=True)
    for name in ("sources", "assets"):
        (stage / name).symlink_to((parent / name).resolve(strict=True), target_is_directory=True)
    shutil.copytree(parent / "data", stage / "data")
    shutil.copytree(parent / "initial-sdk", stage / "initial-sdk")
    for name in (
        "contact.json",
        "daily.json",
        "floor_resets.json",
        "floor-com.npz",
        "floor-support.json",
        "floor-support.npz",
        "lying-training-panel.json",
        "exercise-panel.json",
        "stationary-clearances.json",
        "trunk-geometry.json",
    ):
        shutil.copy2(parent / name, stage / name)
    for name in ("initial.pt", "last.pt"):
        shutil.copy2(parent / "teacher/initial.pt", stage / "teacher" / name)


def prepare(parent, study, output):
    parent = parent.resolve(strict=True)
    study = study.resolve(strict=True)
    output = output.absolute()
    if output.exists():
        raise FileExistsError(output)
    proof = read(study / "verified.json")
    audit = read(parent / "audit.json")
    if (
        audit["state"] != "COMPLETED"
        or audit["last"] != digest(parent / "teacher/last.pt")
        or proof["split"] != "train"
        or not proof["ready"]
        or proof["teacher"] != audit["last"]
        or proof["panel"] != digest(parent / "lying-training-panel.json")
        or proof["trials"] != digest(study / "trials.json")
        or audit["initial"] != digest(parent / "teacher/initial.pt")
    ):
        raise ValueError("The training poses must be verified with the audited parent teacher")
    config = (parent / "teacher/train.yaml").read_text()
    old = "pm01.retained_ppo.FloorTrunkGeometryCallback"
    if config.count(old) != 1:
        raise ValueError("Expected the SDK trunk geometry teacher callback")
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "work"
        copy_floor_teacher_inputs(parent, stage)
        (stage / "teacher/train.yaml").write_text(
            config.replace(old, "pm01.retained_ppo.FloorNeighborStartsCallback")
        )
        shutil.copy2(study / "verified.json", stage / "neighbor-starts.json")
        write(
            stage / "neighbor-source.json",
            dict(
                parent=str(parent),
                study=str(study),
                teacher=audit["last"],
                common_initial=audit["initial"],
                proof=digest(study / "verified.json"),
                independent_test_used=False,
            ),
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
