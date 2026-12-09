"""Count physical recoveries, matched starts and distinct sources for one SDK controller."""

from collections import Counter
from math import isfinite

from pm01.lying_recovery_references import contact_group


def loaded_regions(case):
    """Return upper-body regions individually bearing at least 10% of robot weight."""
    forces = case["early_peak_nonfoot_load_n"]
    fraction = case["early_peak_nonfoot_weight_fraction"]
    if not isfinite(fraction) or fraction < 0 or any(not isfinite(f) or f < 0 for f in forces.values()):
        raise ValueError("Invalid SDK contact load")
    total = sum(forces.values())
    if (total > 0) != (fraction > 0):
        raise ValueError("Inconsistent total non-foot force and weight fraction")
    if not case["floor_start"] or not total:
        return {}
    loads = Counter()
    for body, force in forces.items():
        region = contact_group(body)
        if region:
            loads[region] += force
    return {region: force / total * fraction for region, force in loads.items()
            if force / total * fraction >= 0.10}


def measured_support(report, panel, controller, training_motions=()):
    """Count holds from individually loaded regions and separate exposure to the original recording."""
    # Check hold receipts, including the 100 physical ticks, before aggregating.
    verified = by_start(report, panel, controller)
    motions = {r["key"]: r for r in panel["motions"]}
    trained = {(r["source"], tuple(r["frames"])) for r in training_motions}
    recordings = {source for source, _ in trained}
    unique = {}
    for row in report["cases"]:
        if row["controller"] != controller:
            continue
        motion = motions[row["clip"]]
        source, span = source_interval(motion)
        key = (source, span, row["start_frame"], row["damping"], row["delay_ms"], row["seed"])
        assert key in verified
        values = (loaded_regions(row), row["strict_hold"])
        if key in unique and unique[key] != values:
            raise ValueError(f"Conflicting regional loads for duplicate condition {key}")
        unique[key] = values
    by_exposure = {}
    loaded, held, delays = Counter(), Counter(), Counter()
    starts = holds = 0
    for (source, span, _, _, delay, _), (regions, hold) in unique.items():
        kind = ("trained_window" if (source, span) in trained else
                "other_window_same_recording" if source in recordings else "other_recording")
        section = by_exposure.setdefault(kind, dict(conditions=0, any_holds=0, loaded=0, loaded_holds=0))
        section["conditions"] += 1
        section["any_holds"] += int(hold)
        if regions:
            section["loaded"] += 1
            section["loaded_holds"] += int(hold)
            starts += 1
            holds += int(hold)
            loaded.update(regions.keys())
            if hold:
                held.update(regions.keys())
                delays[delay] += 1
    return dict(conditions=len(unique), loaded=starts, loaded_holds=holds, loaded_by_region=dict(loaded),
                held_by_region=dict(held), holds_by_delay=dict(delays), exposure=by_exposure)


def source_interval(motion):
    source = motion.get("source")
    if not source:
        take, separator, frame = motion["key"].rpartition("_floor50_")
        source = take + ".bvh" if separator and frame.isdigit() else motion["key"]
    return source, tuple(motion.get("frames", ())) or motion["key"]


def improved_floor_panels(current, initial, matched):
    """Require both control comparisons and successes at multiple delays in the improving panel."""
    improved = False
    for name in ("bones", "lafan"):
        row = current[name]
        legacy = max(initial[name]["upper_body_holds"], matched[name]["upper_body_holds"])
        regional = max(initial[name]["regional"]["loaded_holds"], matched[name]["regional"]["loaded_holds"])
        if row["upper_body_holds"] < legacy or row["regional"]["loaded_holds"] < regional:
            return False
        if (row["upper_body_holds"] > legacy and row["regional"]["loaded_holds"] > regional
                and len(row["successful_delays"]) >= 2 and len(row["regional"]["holds_by_delay"]) >= 2):
            improved = True
    return improved


def by_start(report, panel, controller):
    rows = {r["key"]: r for r in panel["motions"]}
    selected = {}
    for r in report["cases"]:
        if r["controller"] != controller:
            continue
        m = rows[r["clip"]]
        source, span = source_interval(m)
        key = (source, span, r["start_frame"], r["damping"], r["delay_ms"], r["seed"])
        loads = r["early_peak_nonfoot_load_n"]
        body = max(loads, key=loads.get) if loads else ""
        group = contact_group(body) if r["floor_start"] and r["early_peak_nonfoot_weight_fraction"] >= 0.1 else None
        hold = r["strict_hold"]
        if hold and not (r["floor_start"] and r["source_recovered"] and r["hold_ticks"] == 100
                         and r["upright_feet_only_ticks"] == 100 and r["max_drift_m"] <= 0.20):
            raise ValueError("Hold receipt is inconsistent with physical measurements")
        result = (r["floor_start"], group, hold, r["source_recovered"], r["survival_s"])
        if key in selected and selected[key] != result:
            raise ValueError(f"Inconsistent physical results for duplicated source window {key}")
        selected[key] = result
    if not selected:
        raise ValueError(f"No SDK cases for {controller}")
    return selected


def compare(report, panel, controller, baseline, baseline_controller):
    current = by_start(report, panel, controller)
    old = by_start(baseline, panel, baseline_controller)
    if current.keys() != old.keys():
        raise ValueError("SDK conditions differ between controllers")

    def success(row):
        return row[1] is not None and row[2]

    successes = [key for key, row in current.items() if success(row)]
    paired = [k for k in current if current[k][1] is not None and old[k][1] is not None]
    loaded_by_group = Counter(row[1] for row in current.values() if row[1])
    holds_by_group = Counter(current[k][1] for k in successes)
    return dict(
        conditions=len(current), actual_floor=sum(v[0] for v in current.values()),
        any_rises=sum(v[3] for v in current.values()), any_holds=sum(v[2] for v in current.values()),
        upper_body_starts=sum(loaded_by_group.values()), upper_body_holds=len(successes),
        supported_by_group=dict(loaded_by_group), held_by_group=dict(holds_by_group),
        successful_sources=sorted({k[0] for k in successes}), successful_delays=sorted({k[4] for k in successes}),
        paired_upper_body_starts=len(paired), paired_holds=sum(current[k][2] for k in paired),
        paired_baseline_holds=sum(old[k][2] for k in paired),
        gain=sum(success(current[k]) and not success(old[k]) for k in current),
        loss=sum(success(old[k]) and not success(current[k]) for k in current),
        mean_tracking_s=sum(v[4] for v in current.values()) / len(current),
    )
