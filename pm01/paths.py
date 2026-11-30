"""Logical artifact paths shared by a single independent training run."""

import hashlib
import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parent
WORK = Path(os.environ["PM01_WORK"]).resolve()
ASSETS = WORK / "assets"
DATA = WORK / "data"
DESCRIPTION = Path(os.environ.get("PM01_DESCRIPTION", WORK / "sources/description")).resolve()
SDK = Path(os.environ.get("PM01_SDK", WORK / "sources/sdk")).resolve()
GMR = WORK / "sources/gmr"
CONFIG = PACKAGE / "config"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())
