"""Audit the actual rollout frames and the six PPO strata of a completed teacher restart."""

import math

from pm01.pipeline import digest, read
from pm01.retention_trial import ANCHORS
from pm01.verify_recipe import require

# Fixed by the 18k -> 24k full-data experiment and its training.yaml.
PARENT = 18000
REPORTS = (20000, 22000, 24000)
GROUPS = ("walk", "other")
DELAYS = (0, 20, 40)
EPOCHS = 5
MINIBATCHES = 4


def _check(row, previous, arm, step, parent_sha, anchor_sha):
    start = 20000 if arm in ANCHORS else PARENT
    if arm in ANCHORS:
        require(
            anchor_sha
            and row["anchor"] == anchor_sha
            and row["anchor_updates"] == (18000 if arm == "anchor18" else 20000)
            and (anchor_sha == parent_sha) == (arm == "anchor20"),
            f"Wrong action source at {step}",
        )
    require(
        row["arm"] == arm
        and row["parent"] == parent_sha
        and row["parent_updates"] == start
        and row["update"] == step
        and row["retention_weight"] == 0.1,
        f"Wrong exposure source at {step}",
    )
    # Inspect both the cumulative totals and the increments between receipts.
    delta = {}
    for key in (
        "batches",
        "valid_frames",
        "loss_sum",
        "frame_loss_sum",
        *(f"{g}_frames" for g in (*GROUPS, "bones")),
        *(f"frames_{ms}ms" for ms in DELAYS),
        *(
            f"{g}_{ms}ms_{field}"
            for g in GROUPS
            for ms in DELAYS
            for field in ("frames", "error_sum", "weight_sum")
        ),
    ):
        value = row[key]
        require(type(value) in (float, int) and math.isfinite(value), f"Invalid {key} at {step}")
        if "frames" in key or key == "batches":
            require(type(value) is int, f"Noninteger count {key} at {step}")
        delta[key] = value - previous.get(key, 0)
        require(delta[key] >= 0, f"Decreasing {key} at {step}")
    updates = step - previous.get("update", start)
    frames = 1024 * 24 * updates
    batches = EPOCHS * MINIBATCHES * updates
    require(
        delta["batches"] == batches
        and sum(delta[f"{g}_frames"] for g in (*GROUPS, "bones")) == frames
        and sum(delta[f"frames_{d}ms"] for d in DELAYS) == frames
        and delta["valid_frames"] == EPOCHS * (delta["walk_frames"] + delta["other_frames"]),
        f"Wrong rollout or minibatch count at {step}",
    )
    weight, error = 0.0, 0.0
    for group in GROUPS:
        count = 0
        for ms in DELAYS:
            label = f"{group}_{ms}ms"
            n, e, w = (delta[f"{label}_{key}"] for key in ("frames", "error_sum", "weight_sum"))
            require(n % EPOCHS == 0 and (n > 0 or e == w == 0), f"Inconsistent exposure for {label} at {step}")
            if group == "other" and arm in ("walk", "walk_delay"):
                require(w == 0, f"Masked frames contributed weight at {step}")
            else:
                require((n > 0) == (w > 0), f"Missing or spurious weight for {label} at {step}")
            count += n
            error += e
            weight += w
        require(count == EPOCHS * delta[f"{group}_frames"], f"Wrong {group} count at {step}")
    require(math.isclose(error, delta["frame_loss_sum"], rel_tol=1e-5), f"Inconsistent error sum at {step}")
    require(weight <= batches * 1.00001, f"Excess applied weight at {step}")
    for ms in DELAYS:
        count = sum(delta[f"{g}_{ms}ms_frames"] for g in GROUPS)
        require(count <= EPOCHS * delta[f"frames_{ms}ms"], f"Too many LAFAN frames at {ms} ms")
        if arm in ("delay", *ANCHORS):
            # Empirical invariant of this full-data comparison. A missing delay bin
            # can legitimately change the mean in a smaller training recipe.
            mass = sum(delta[f"{g}_{ms}ms_weight_sum"] for g in GROUPS)
            require(math.isclose(mass, batches / 3, rel_tol=1e-5), f"Unequal delay weights at {step}")


def _summary(row, start):
    def diff(key):
        return row[key] - start.get(key, 0)

    batches = diff("batches")
    strata = {}
    for group in GROUPS:
        for ms in DELAYS:
            label = f"{group}_{ms}ms"
            frames, error, weight = (diff(f"{label}_{field}") for field in ("frames", "error_sum", "weight_sum"))
            strata[label] = dict(
                rollout_frames=frames // EPOCHS,
                ppo_frames=frames,
                error_sum=error,
                normalized_mse=error / frames if frames else None,
                weight_sum=weight,
                weight_per_batch=weight / batches,
            )
    return dict(
        updates=diff("update"),
        batches=batches,
        rollout_frames=sum(diff(f"frames_{ms}ms") for ms in DELAYS),
        bones_frames=diff("bones_frames"),
        ppo_lafan_frames=diff("valid_frames"),
        mean_penalty_before_coefficient=diff("loss_sum") / batches,
        strata=strata,
    )


def audit_exposure(folder, arm, parent_sha, *, anchor_sha=None):
    """Verify all on-disk receipts and report cumulative and disjoint 2k windows."""
    require(arm in ("delay", "walk", "walk_delay", *ANCHORS), "Expected a retention experiment")
    hashes, cumulative, windows = {}, {}, {}
    parent = 20000 if arm in ANCHORS else PARENT
    previous, start = {}, {"update": parent}
    for step in (parent + 1, *range(parent + 100, 24001, 100)):
        path = folder / f"retention-{step}.json"
        row = read(path)
        _check(row, previous, arm, step, parent_sha, anchor_sha)
        hashes[path.name] = digest(path)
        previous = row
        if step in REPORTS:
            cumulative[str(step)] = _summary(row, {"update": parent})
            windows[str(step)] = _summary(row, start)
            start = row
    return dict(receipt_sha256=hashes, cumulative=cumulative, windows=windows)
