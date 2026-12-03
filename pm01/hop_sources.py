"""Build geometrically checked hop commands from two simulated teachers using training starts."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import joblib
import numpy as np

from pm01 import native_references
from pm01.contact_projection import project
from pm01.evaluate import SDKWalk, settings
from pm01.hop_teacher import BOUNDS, TRAIN_STARTS, simulate_task, worker_init
from pm01.multimotion_audit import MotionAudit
from pm01.paths import digest, read, write


def build(policy, direct, touchdown, out, workers):
    parameters = {}
    for name, file in (("direct", direct), ("touchdown", touchdown)):
        p = np.array(read(file)["parameters"], dtype=float)
        if (
            p.shape != (len(BOUNDS),)
            or not np.isfinite(p).all()
            or np.any((p < BOUNDS[:, 0]) | (p > BOUNDS[:, 1]))
        ):
            raise ValueError(f"Invalid parameters for {name}")
        parameters[name] = p
    out.mkdir(parents=True, exist_ok=False)
    source_hash = digest(policy)
    delays = (0, 20, 40)
    calibration = [(ms, g, s) for ms in delays for g in ("sdk", "nominal") for s in (911980, 529804, 641901)]
    validation = [
        (ms, g, s) for ms in delays for g in ("sdk", "nominal") for s in (841663, 473206, 692145, 354741)
    ]
    write(
        out / "plan.json",
        dict(
            parent_sha256=source_hash,
            direct_sha256=digest(direct),
            touchdown_sha256=digest(touchdown),
            train=TRAIN_STARTS,
            calibration=calibration,
            validation=validation,
        ),
    )
    reference_options = {}
    records = []
    scores = {}
    bands = []
    with get_context("fork").Pool(workers, initializer=worker_init, initargs=(policy,)) as pool:
        sdk = SDKWalk(settings())
        geometry = MotionAudit()
        native_references.audit = geometry
        for name, p in parameters.items():
            feedback = name == "touchdown"
            tasks = []
            for ms, damping, seed in TRAIN_STARTS[feedback]:
                trace = out / f"{name}-train-{ms}-{damping}-{seed}.npy"
                tasks.append((p, (ms, damping, seed), feedback, trace))
            for task, row in zip(tasks, pool.map(simulate_task, tasks), strict=True):
                trace = task[-1]
                entry = dict(sim=row, teacher=name, trace=trace.name, trace_sha256=digest(trace))
                records.append(entry)
                if not row["success"]:
                    continue
                item, bounds = native_references.convert(np.load(trace, allow_pickle=False), sdk.m, True)
                raw = geometry.check(item)
                checked = raw
                if not checked["accepted"]:
                    item, corrections = project(item, geometry)
                    checked = corrections["geometry"]
                    entry["projection"] = corrections
                entry.update(convert=bounds, raw_geometry=raw, checked_geometry=checked)
                if checked["accepted"]:
                    path = trace.with_suffix(".pkl")
                    joblib.dump(item, path)
                    entry.update(reference=path.name, sha256=digest(path))
                    reference_options.setdefault((name, row["delay_ms"]), entry)
            scores[name] = pool.map(simulate_task, [(p, k, feedback, None) for k in calibration])
        write(out / "training.json", dict(training=records, calibration=scores))
        for delay in delays:

            def rank(name):
                rows = [r for r in scores[name] if r["delay_ms"] == delay]
                return (
                    sum(r["success"] for r in rows),
                    min(r["frames"] for r in rows),
                    -sum(abs(r["clearance_m"] - 0.08) for r in rows),
                )

            eligible = [name for name in parameters if (name, delay) in reference_options]
            if not eligible:
                raise ValueError(
                    f"No physically demonstrated and geometry-checked training reference for {delay} ms"
                )
            name = max(eligible, key=rank)
            ref = reference_options[name, delay]
            bands.append(
                dict(
                    delay_ms=delay,
                    teacher=name,
                    parameters=parameters[name].tolist(),
                    feedback=name == "touchdown",
                    reference=ref["reference"],
                    sha256=ref["sha256"],
                    split="train",
                )
            )
        write(out / "sources.json", dict(parent_sha256=source_hash, bands=bands))
        by_delay = {b["delay_ms"]: b for b in bands}
        tasks = [
            (by_delay[ms]["parameters"], (ms, g, s), by_delay[ms]["feedback"], None) for ms, g, s in validation
        ]
        checked = pool.map(simulate_task, tasks)
    write(
        out / "teacher-validation.json",
        dict(
            sources_sha256=digest(out / "sources.json"),
            cases=checked,
            passed=sum(r["success"] for r in checked),
            conditions=len(checked),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "direct", "touchdown", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("A positive worker count is required")
    build(**vars(args))
