"""Rebuild the actor-disjoint PM01 catalog from BONES-SEED metadata and a CSV extraction."""

import argparse
import csv
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile


def actor_split(person):
    if not person or person != person.strip():
        raise ValueError("Missing or ambiguous BONES actor")
    key = ("pm01-bones-actor-split-v1:" + person).encode()
    bucket = int(sha256(key).hexdigest()[:8], 16) % 10000
    return "train" if bucket < 8000 else "validation" if bucket < 9000 else "test"


def records(metadata, available):
    seen = set()
    for row in metadata:
        source = row["move_g1_path"]
        path = Path(source)
        actor = row["actor_uid"]
        if (actor != row["take_actor"] or path.is_absolute() or ".." in path.parts
                or path.as_posix() != source or source in seen):
            raise ValueError(f"Invalid actor or repeated/unsafe recording path: {source}")
        seen.add(source)
        yield dict(key=row["filename"], actor=actor, take=row["take_name"], source=source,
                   category=row["category"], package=row["package"], mirrored=row["is_mirror"].lower() == "true",
                   declared_frames=int(row["move_duration_frames"]), split=actor_split(actor),
                   locally_available=source in available)


def build(metadata, bones, output):
    if output.exists():
        raise FileExistsError(output)
    base = bones / "g1/csv"
    if not base.is_dir():
        raise ValueError("Expected the BONES extraction containing g1/csv")
    available = {(Path(parent) / f).relative_to(bones).as_posix()
                 for parent, _, files in os.walk(base) for f in files if f.endswith(".csv")}
    with metadata.open(newline="", encoding="utf-8") as stream:
        rows = list(records(csv.DictReader(stream), available))
    if not any(r["locally_available"] for r in rows):
        raise ValueError("No matching BONES recordings")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(rows, stream, indent=2)
            stream.write("\n")
            stream.flush()
            # Never replace an inventory that another run may already have frozen.
            os.link(tmp, output)
        finally:
            tmp.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "bones", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    build(**vars(parser.parse_args()))
