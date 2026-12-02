"""Fit both motion input modes and exercise the planner after selecting the robot controller."""

import subprocess
import sys
from pm01.paths import DATA, WORK, read, write, digest


def run(args):
    result = WORK / "evaluation/complete.json"
    policy = WORK / read(result)["selected"] / "last.pt"
    root = WORK / "modes"
    root.mkdir(exist_ok=True)
    shared = ["--work", str(WORK), "--policy", str(policy)]
    tracking = ["--project", args.project] + (["--no-wandb"] if args.no_wandb else [])

    def execute(module, opts):
        subprocess.run(
            [sys.executable, "-m", "pm01." + module, *shared, *map(str, opts)], check=True
        )

    for mode in ("smpl", "vr", "headset"):
        output = root / (mode + ".pt")
        receipt = output.with_suffix(".json")
        if (
            receipt.exists()
            and output.exists()
            and read(receipt)["controller"] == digest(policy)
            and read(receipt)["adapter"] == digest(output)
        ):
            continue
        opts = [
            "--mode",
            mode,
            "--output",
            output,
            "--library",
            DATA / "train.pkl",
            "--bones",
            args.bones,
            "--smpl-dir",
            args.smpl_dir,
            *tracking,
        ]
        if args.backend == "isaac":
            opts += ["--device", "cuda"]
        if args.profile == "full":
            if mode == "headset":
                opts += ["--clips", "768", "--frames", "96", "--steps", "2200", "--lr", ".0005"]
            else:
                opts += ["--clips", "1536", "--frames", "80", "--steps", "2400"]
        if args.profile == "smoke":
            opts += ["--clips", "1", "--frames", "16", "--steps", "2"]
        execute("align_modes", opts)
    reference = root / "headset-reference.pt"
    receipt = reference.with_suffix(".json")
    clips, updates = (1, 2) if args.profile == "smoke" else (3600, 14000)
    source_sha = digest(DATA / "train.pkl")
    previous = read(receipt) if receipt.is_file() else {}
    if not (
        reference.is_file()
        and previous.get("source_sha256") == source_sha
        and previous.get("weights_sha256") == digest(reference)
        and previous.get("steps") == updates
    ):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pm01.headset_reference",
                "--library",
                str(DATA / "train.pkl"),
                "--bones",
                str(args.bones),
                "--output",
                str(reference),
                "--clips",
                str(clips),
                "--steps",
                str(updates),
                *tracking,
            ],
            check=True,
        )
    execute(
        "mode_panel",
        [
            "--bones",
            args.bones,
            "--smpl-dir",
            args.smpl_dir,
            "--smpl-adapter",
            root / "smpl.pt",
            "--headset",
            "--tracker-adapter",
            root / "headset.pt",
            "--tracker-reference",
            reference,
            *(["--planner", args.planner] if args.planner else []),
            "--vr-adapter",
            root / "vr.pt",
            "--library",
            DATA / "validation.pkl",
            "--count",
            1 if args.profile == "smoke" else 64,
            "--output",
            root / "validation.json",
            *tracking,
        ],
    )
    records = read(DATA / "manifest.json")["clips"]
    row = next(r for r in records if r["split"] == "validation" and r["source"].endswith(".csv"))
    for name, speed in [("walk", 0.8), ("run", 2.2)]:
        opts = [
            "--mode",
            "planner",
            "--command",
            10,
            speed,
            0,
            0,
            "--csv",
            args.bones / row["source"],
            "--output",
            root / (name + ".json"),
        ]
        if args.planner:
            opts += ["--planner", args.planner]
        execute("sim", opts)
    execute(
        "gesture_probe",
        [
            "--adapter",
            root / "headset.pt",
            "--hands",
            "position",
            "--output",
            root / "walking_hand.json",
            *(["--planner", args.planner] if args.planner else []),
            *tracking,
        ],
    )
    write(
        root / "complete.json",
        dict(
            controller=digest(policy),
            tracker_reference=digest(reference),
            validation=digest(root / "validation.json"),
            planner_walk=digest(root / "walk.json"),
            planner_run=digest(root / "run.json"),
            walking_hand=digest(root / "walking_hand.json"),
        ),
    )
