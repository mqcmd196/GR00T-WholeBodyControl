#!/bin/bash
# Local PM01 dataset locations for the shared GEAR-SONIC workspace.
# Invoke with --check to inspect the sources without creating any job.
set -eo pipefail
checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
site=$(cd "${PM01_SITE_ROOT:-$checkout/..}" && pwd)
case "${1:-}" in
    --check) [[ $# == 1 ]] || exit 2 ;;
    --work|--plan-only) [[ $# == 2 && -n "$2" ]] || exit 2
            dest=$(realpath -m -- "$2") ;;
    *) printf 'Use %s --check or %s --work DIRECTORY\n' "$0" "$0"; exit 2 ;;
esac
if [[ ! -r "$site/slurm/env.sh" ]]; then
    printf 'Expected the shared workspace under %s. Use pm01.pipeline directly on other clusters.\n' "$site" >&2
    exit 2
fi
source "$site/slurm/env.sh"
set -u
# A restarted CPU driver and its preflight must use the same code as a queued worker.
if [[ "$1" != --check && -f "$dest/checkout/manifest.json" && -f "$dest/pipeline.json" ]]; then
    checkout="$dest/checkout"
fi
cd "$checkout"
export PYTHONPATH="$PWD:$site/pm01-clean-validation/ort" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HYDRA_FULL_ERROR=1 PYTHONFAULTHANDLER=1
unset WANDB_RUN_ID WANDB_RESUME WANDB_RUN_GROUP PM01_TEACHER_SEGMENT PM01_KEEP_EVERY
bones="$site/datasets/bones_seed/g1"
lafan="$site/datasets/lafan1/lafan1.zip"
smpl="$site/GR00T-WholeBodyControl/data/smpl_filtered"
sdk="$site/external/engineai_sdk_model/6065bb219e3c15cbf93ab240fcfd737d6f007816"
description="$site/external/engineai_robotics_description"
gmr="$site/external/engineai_gmr"
g1="$site/.hf_cache/hub/models--nvidia--GEAR-SONIC/snapshots/6733128a3d8a523b1418b06bca3cdf61c8b0987f/sonic_release/last.pt"
planner="$site/pm01-clean-validation/assets/planner.download"
runner="$checkout/pm01/slurm_stage.py"
for tool in sbatch scontrol sacct python; do command -v "$tool" >/dev/null; done
test -x "$runner"
PM01_WORK="$PWD" python -B - "$g1" "$planner" "$sdk" "$description" "$gmr" "$bones" "$lafan" "$smpl" <<'PY'
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

from pm01.paths import CONFIG, digest, read
from pm01.planner import SHA as PLANNER_SHA
from pm01.sources import DESCRIPTION_REV, G1_SHA, GMR_REV

g1, planner, sdk, description, gmr, bones, lafan, smpl = map(Path, sys.argv[1:])


def require(ok, name):
    if not ok:
        raise ValueError(f"Check input {name}")


for path, expected in ((g1, G1_SHA), (planner, PLANNER_SHA)):
    require(digest(path) == expected, path)
for name, blob in read(CONFIG / "sdk-blobs.json").items():
    data = (sdk / name).read_bytes()
    require(hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == blob, name)
for directory, revision in ((description, DESCRIPTION_REV), (gmr, GMR_REV)):
    actual = subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"], text=True)
    require(actual.strip() == revision, directory)
with (CONFIG / "motions.tsv").open() as stream:
    rows = csv.DictReader(stream, delimiter="\t")
    selected = next(row for row in rows if row["source"].endswith(".csv") and row["split"] == "train")
require(digest(bones / selected["source"]) == selected["sha256"], bones)
require((smpl / (selected["key"] + ".pkl")).is_file(), smpl)
require(zipfile.is_zipfile(lafan), lafan)
print("G1, planner, SDK, model revisions and example motion inputs checked.")
PY
if [[ "$1" == --check ]]; then
    python -B -m pm01.pipeline --help >/dev/null
    printf 'No jobs submitted. Checkout %s\n' "$(git rev-parse HEAD)"
    exit 0
fi
extra=()
if [[ "$1" == --plan-only ]]; then extra+=(--plan-only); fi
exec python -B -u -m pm01.pipeline --work "$dest" --stage-runner "$runner" "${extra[@]}" \
    --bones "$bones" --lafan "$lafan" --smpl-dir "$smpl" --sdk "$sdk" \
    --description "$description" --gmr-source "$gmr" --checkpoint "$g1" --planner "$planner" --workers 2
