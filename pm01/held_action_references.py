"""Build training references from the same held-action SDK rollouts that supply labels."""

from pathlib import Path
import tempfile

import joblib
import numpy as np

from pm01.native_action_clock import HeldActionTeacher


def prepare(args, meta, train_keys):
    from pm01 import native_references
    from pm01.bootstrap_velocity import input_recipe
    from pm01.evaluate import SDKWalk, settings
    from pm01.paths import ASSETS, CONFIG, SDK, digest, read, write

    weights = args.teacher / "selected.npy"
    recipe = dict(
        bank=digest(args.bank / "bank.json"),
        teacher=digest(weights),
        sdk=input_recipe(SDK, args.gait),
        geometry=digest(ASSETS / "pm01_edu.xml"),
        joint_limits=digest(ASSETS / "pm01_edu.urdf"),
        config=digest(CONFIG / "training.yaml"),
        clock=digest(Path(__file__).with_name("native_action_clock.py")),
        conversion=digest(Path(native_references.__file__)),
        builder=digest(Path(__file__)),
    )
    path = args.out / "held_train.pkl"
    manifest = args.out / "held_references.json"
    if manifest.exists():
        saved = read(manifest)
        if saved["recipe"] != recipe or saved["train_sha256"] != digest(path):
            raise ValueError(
                "The saved held-action reference bank has different inputs or contents"
            )
        return saved
    native_references.initialize(SDK, args.gait, weights)
    sdk = SDKWalk(settings())
    held = HeldActionTeacher(SDK, args.gait, weights, sdk)
    nominal = sdk.kd.copy()
    original = joblib.load(args.bank / "train.pkl")
    library, rows = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        trace = Path(folder) / "held.npy"
        for key in sorted(train_keys):
            row = meta["cases"][key]
            if row["delay_ms"] != 0:
                continue
            profile = row["damping"]
            sdk.kd = nominal if profile == "nominal" else nominal.clip(*held.clamp)
            condition = (row["seed"], 0, profile, True, 1.3, 0.12)
            performance = held.measure(condition, compensate=True, trajectory=trace)
            poses = np.load(trace, allow_pickle=False)
            record = dict(
                seed=row["seed"],
                damping=profile,
                native=performance,
                clipped=held.saturated,
                pose_sha256=digest(trace),
                frames=len(poses),
            )
            rows[key] = record
            if not performance["fast"] or held.saturated:
                continue
            item, conversion = native_references.convert(poses, held.model, True)
            geometry = native_references.audit.check(item)
            if len(item["dof"]) != len(original[key]["dof"]):
                raise ValueError(
                    f"Held and original training trajectories have different lengths: {key}"
                )
            q_error = item["dof"] - original[key]["dof"]
            xy_error = item["root_trans_offset"][:, :2] - original[key]["root_trans_offset"][:, :2]
            record.update(
                geometry=geometry,
                conversion=conversion,
                joint_rms_rad=float(np.sqrt(np.mean(q_error**2))),
                joint_p95_abs_rad=float(np.quantile(np.abs(q_error), 0.95)),
                root_xy_rms_m=float(np.sqrt(np.mean(np.sum(xy_error**2, axis=1)))),
            )
            if geometry["accepted"]:
                library[key] = item
    if len({rows[key]["seed"] for key in library}) < 4:
        raise ValueError("Fewer than four training starts yield valid held-action references")
    tmp = path.with_suffix(".pkl.tmp")
    joblib.dump(library, tmp)
    tmp.replace(path)
    report = dict(recipe=recipe, sources=rows, accepted=sorted(library), train_sha256=digest(path))
    write(manifest, report)
    return report
