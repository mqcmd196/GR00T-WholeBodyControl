"""Measure reference heading jumps and their timing in recorded floor-recovery trials."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import source_interval
from pm01.paths import digest, read, write


def profile(panel, report):
    spec, raw = read(panel), read(report)
    if raw["plan"] != digest(panel) or raw["start_frames"] != [0] or raw["split"] not in ("train", "validation"):
        raise ValueError("Expected matching stationary SDK trials")
    rows = [row for row in spec["motions"] if row["split"] == raw["split"]]
    refs = load_floor_references(settings(), rows)
    windows, cases = {}, {}
    for row in rows:
        clip = row["key"]
        source = source_interval(row)
        if source in windows:
            continue
        ref = refs[clip]
        q = ref["root_quat_w"].astype(np.float64)
        r = Rotation.from_quat(q, scalar_first=True)
        m = r.as_matrix()
        yaw = np.arctan2(m[:, 1, 0], m[:, 0, 0])
        twist = 2 * np.arctan2(q[:, 3], q[:, 0])

        def steps(angle):
            return np.abs(np.rad2deg(np.angle(np.exp(1j * np.diff(angle)))))

        turn = (r[:-1].inv() * r[1:]).magnitude() * 180 / np.pi
        low = ref["root_pos_w"][:-1, 2] < .55
        eligible = low & (turn < 10)
        jumps = np.flatnonzero(eligible & (steps(yaw) > 20)) + 1
        twist_jumps = np.flatnonzero(eligible & (steps(twist) > 20)) + 1
        windows[source] = dict(clip=clip, source=source[0], frames=source[1], low_frames=int(low.sum()),
                               projected_jump_ticks=jumps.tolist(), twist_jump_ticks=twist_jumps.tolist(),
                               min_twist_norm=float(np.min(1 + m[:, 2, 2])),
                               peak_projected_step_deg=float(steps(yaw)[eligible].max(initial=0)),
                               peak_twist_step_deg=float(steps(twist)[eligible].max(initial=0)))
        for trial in raw["cases"]:
            if trial["clip"] != clip or trial["controller"] != "teacher":
                continue
            ident = source + (trial["damping"], trial["delay_ms"], trial["seed"])
            if ident in cases:
                raise ValueError("Duplicate SDK condition")
            # Commands run before checking termination. survival_s includes the final control step.
            ticks = round(trial["survival_s"] * 50)
            cases[ident] = dict(clip=clip, delay_ms=trial["delay_ms"], damping=trial["damping"],
                                seed=trial["seed"], held=trial["strict_hold"], ticks=ticks,
                                saw_jump=bool((jumps < ticks).any()))
    if not cases:
        raise ValueError("No matching teacher conditions")
    measured = list(windows.values())
    return dict(panel=digest(panel), report=digest(report), teacher=raw["teacher"], split=raw["split"],
                windows=measured, cases=list(cases.values()),
                summary=dict(windows=len(measured), physical_trials=len(cases),
                             low_frames=sum(w["low_frames"] for w in measured),
                             original_jumps=sum(len(w["projected_jump_ticks"]) for w in measured),
                             twist_jumps=sum(len(w["twist_jump_ticks"]) for w in measured),
                             affected_windows=sum(bool(w["projected_jump_ticks"]) for w in measured),
                             physical_trials_reaching_jump=sum(c["saw_jump"] for c in cases.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    write(args.output, profile(args.panel, args.report))
