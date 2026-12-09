"""Count physical recoveries, matched starts and distinct sources for one SDK controller."""

from collections import Counter

from pm01.lying_recovery_references import contact_group


def by_start(report, panel, controller):
    rows = {r["key"]: r for r in panel["motions"]}
    selected = {}
    for r in report["cases"]:
        if r["controller"] != controller:
            continue
        m = rows[r["clip"]]
        source = m.get("source")
        if not source:
            take, separator, frame = m["key"].rpartition("_floor50_")
            source = take + ".bvh" if separator and frame.isdigit() else m["key"]
        span = tuple(m.get("frames", ()))
        key = (source, span if span else m["key"], r["start_frame"], r["damping"], r["delay_ms"], r["seed"])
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
