"""Fit a short PICO-format SMPL forecast and compare it with extrapolation at equal lookahead."""

import argparse
import csv
import os
from pathlib import Path
from types import SimpleNamespace

from pm01.paths import CONFIG, DATA, PACKAGE, WORK, digest, read, write


def panel(catalog, manifest, paired):
    """Select only complete paired, held-out BONES sources used by this training recipe."""
    held = set(paired["held_subjects"])
    if paired["held_hash_overlap"] or set(paired["subjects"]) & held:
        raise ValueError("Training and validation people overlap")
    index = {r["key"]: r for r in catalog}
    if any(index[k]["split"] != "train" or index[k]["subject"] in held for k in paired["keys"]):
        raise ValueError("Unexpected predictor training subject")
    records = []
    for row in manifest["clips"]:
        if row["split"] != "validation" or not row["source"].endswith(".csv"):
            continue
        known = index[row["key"]]
        if row["subject"] not in held or any(row[k] != known[k] for k in ("subject", "source", "sha256", "split")):
            raise ValueError("Unverified SMPL validation source")
        records.append(dict(key=row["key"], subject=row["subject"]))
    if not records or len({r["key"] for r in records}) != len(records):
        raise ValueError("Expected distinct validation recordings")
    return dict(recordings=records, development=[r["key"] for r in records])


def checked_metrics(results, matched):
    expected = {(k, d, t) for k in matched for d in ("nominal", "sdk") for t in (0, 20, 40)}
    if not expected:
        raise ValueError("No paired validation clips")
    scores = {}
    for method, result in results.items():
        if (result["independent_test_used"] or result["split"] != "development" or result["buffer_ms"] != 60
                or result["input"] != "simulated_pico_smpl24" or not result["smpl_forecast"]
                or ("pico_forecast_sha256" in result) != (method == "adaptive")
                or bool(result.get("pico_adaptive")) != (method == "adaptive")):
            raise ValueError("Unexpected PICO evaluation configuration")
        cases = result["cases"]
        if len(cases) != len(expected) or {(r["clip"], r["damping"], r["delay_ms"]) for r in cases} != expected:
            raise ValueError("Unpaired SDK conditions")
        scores[method] = {(r["clip"], r["damping"], r["delay_ms"]): r["completed"] for r in cases}
    base, adaptive = scores["extrapolation"], scores["adaptive"]
    return dict(conditions=len(expected), extrapolation=sum(base.values()), adaptive=sum(adaptive.values()),
                gained=sum(adaptive[k] and not base[k] for k in expected),
                lost=sum(base[k] and not adaptive[k] for k in expected))


def run(pairs, smpl_dir, bones, workers, project, no_wandb):
    import torch
    from pm01 import pico_forecast, tracker_support_panel

    torch.set_num_threads(1)
    root = WORK / "modes"
    path = root / "pico-60ms"
    selection = read(WORK / "evaluation/complete.json")["selected"]
    policy = WORK / selection / "last.pt"
    smpl = root / "smpl.pt"
    paired = read(pairs / "manifest.json")
    if paired["source_sha256"] != digest(DATA / "train.pkl"):
        raise ValueError("Unexpected paired training library")
    with (CONFIG / "motions.tsv").open() as stream:
        catalog = list(csv.DictReader(stream, delimiter="\t"))
    plan = panel(catalog, read(DATA / "manifest.json"), paired)
    available = {k: digest(smpl_dir / (k + ".pkl")) for k in paired["keys"] + plan["development"]
                 if (smpl_dir / (k + ".pkl")).is_file()}
    matched = set(plan["development"]) & available.keys()
    if not matched:
        raise ValueError("Missing all SMPL validation inputs")
    source = dict(policy=digest(policy), adapter=digest(smpl), pairs=digest(pairs / "manifest.json"),
                  library=digest(DATA / "validation.pkl"), smpl=available,
                  code={name: digest(PACKAGE / (name + ".py")) for name in
                        ("pico_forecast", "pico_recording", "smpl_stream", "tracker_support_panel", "pico_recipe")})
    planfile = path / "plan.json"
    if planfile.exists() and read(planfile) != dict(**plan, source=source):
        raise ValueError("PICO inputs changed. Use a fresh work directory.")
    if not planfile.exists():
        write(planfile, dict(**plan, source=source))
    receipt = path / "complete.json"
    if receipt.exists():
        old = read(receipt)
        if old["plan"] != digest(planfile) or any(digest(path / f) != h for f, h in old["files"].items()):
            raise ValueError("PICO receipt mismatch")
        if old["wandb"] or no_wandb:
            return
    model = path / "predictor"
    if not model.exists():
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=path) as tmp:
            staged = Path(tmp) / "model"
            pico_forecast.train(SimpleNamespace(pairs=pairs, reserve=planfile, smpl_dir=smpl_dir,
                                                workers=workers, output=staged))
            staged.rename(model)
    fit = read(model / "training.json")
    weights = model / "forecast.npz"
    if (fit["reserve"] != digest(planfile) or fit["paired_manifest"] != source["pairs"]
            or fit["weights"] != digest(weights) or fit["held_hash_overlap"]
            or fit["recordings"] != {k: available[k] for k in paired["keys"] if k in available}):
        raise ValueError("Invalid PICO predictor provenance")
    results = {}
    for method in ("extrapolation", "adaptive"):
        output = path / (method + ".json")
        adaptive = method == "adaptive"
        tracker_support_panel.run(SimpleNamespace(
            policy=policy, plan=planfile, output=output, bones=bones, workers=workers, split="development",
            library=DATA / "validation.pkl", tracker=None, smpl=smpl, smpl_dir=smpl_dir, smpl_lookahead=3,
            smpl_forecast=True, pico_adaptive=adaptive, pico_forecast=weights if adaptive else None,
        ))
        result = read(output)
        if (result["policy_sha256"] != source["policy"] or result["input_weights_sha256"] != source["adapter"]
                or result["plan_sha256"] != digest(planfile)
                or (adaptive and result["pico_forecast_sha256"] != fit["weights"])):
            raise ValueError("PICO measurement source changed")
        results[method] = result
    metrics = checked_metrics(results, matched)
    metrics.update(frames=fit["frames"], people=fit["people"], matched=len(matched),
                   missing=len(plan["development"]) - len(matched))
    files = ["predictor/forecast.npz", "predictor/training.json", "extrapolation.json", "adaptive.json"]
    url = None
    if not no_wandb:
        import wandb

        with wandb.init(project=project, group=os.getenv("PM01_GROUP"), job_type="pico-60ms", dir=str(path)) as wb:
            url = wb.url
            wb.log(metrics)
            for name in files:
                wb.save(str(path / name), base_path=str(path), policy="now")
    write(receipt, dict(metrics=metrics, plan=digest(planfile), wandb=url, independent_test_used=False,
                        files={name: digest(path / name) for name in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "smpl-dir", "bones"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", default="GEAR_SONIC_PM01_EDU")
    parser.add_argument("--no-wandb", action="store_true")
    run(**vars(parser.parse_args()))
