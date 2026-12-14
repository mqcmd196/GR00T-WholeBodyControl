"""Replay a training-derived get-up command selector with person-disjoint routing labels."""

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from pm01.evaluate import settings, simulate
from pm01.floor_approach_command import loaded_hold
from pm01.floor_demonstrated_commands import check_examples
from pm01.floor_donor_preview import PREVIEW_TICKS, choose
from pm01.floor_pose_transfer import DELAYS, SEEDS, PoseProbe, align_reference
from pm01.floor_prefix_replay import initial_features
from pm01.floor_stand_handoff import StandHandoff, StandingProbe, final_pose_hold, measure_hold
from pm01.floor_start_probe import load_floor_references
from pm01.lying_recovery_review import compare, measured_support, source_interval
from pm01.modalities import load_actor
from pm01.paths import SDK, digest, read, write

OWN = "__requested__"


def robust(cases):
    return (
        len(cases) == len(SEEDS) * len(DELAYS)
        and {(c["seed"], c["delay_ms"]) for c in cases} == {(s, d) for s in SEEDS for d in DELAYS}
        and all(map(loaded_hold, cases))
    )


def ordered_votes(query, candidates, signatures, labels, excluded_person, excluded_source):
    """Use one nearest start per other person, then three equally weighted people."""
    nearby = sorted(
        (float(np.linalg.norm(query - sig)), k)
        for k, sig in signatures.items()
        if labels[k]["person"] != excluded_person and labels[k]["source"] != excluded_source
    )
    neighbors, people = [], set()
    for distance, k in nearby:
        person = labels[k]["person"]
        if person not in people:
            people.add(person)
            neighbors.append(dict(key=k, person=person, distance=distance))
            if len(neighbors) == 3:
                break
    if len(neighbors) != 3:
        raise ValueError("Three distinct training people are required")
    votes = {key: sum(key in labels[row["key"]]["supported"] for row in neighbors) for key in candidates}
    # Python's stable sort retains the original-first, then pose-distance order for all ties.
    return sorted(candidates, key=lambda key: -votes[key]), dict(neighbors=neighbors, votes=votes)


class RecoveryCommands:
    def __init__(self, cfg, references, library, labels):
        self.cfg = cfg
        self.probe = PoseProbe(cfg)
        drive = OmegaConf.load(SDK / "assets/config/pm01_edu/joint_motor_transform_runner/default.yaml")
        self.nominal = self.probe.kd.copy()
        self.damping = self.nominal.clip(*drive.joint_override_converter_param.damping_clamp)
        self.span = np.ptp(self.probe.m.jnt_range[self.probe.m.dof_jntid[self.probe.dq]], axis=1)
        self.references = references
        self.library = library
        self.labels = labels
        self.signatures = {k: initial_features(references[k], self.span) for k in labels}
        self.examples = {k: initial_features(references[k], self.span) for k in library}

    def score(self, row, c, mode, actor, control):
        sdk = self.probe
        key = row["key"]
        sdk.seed = c["seed"]
        sdk.kd = self.nominal if c["damping"] == "nominal" else self.damping
        target = sdk.reset_ref = self.references[key]
        physical = StandingProbe.init(sdk, target)
        state = np.r_[physical.qpos, physical.qvel]
        if physical.qvel.any():
            raise ValueError("Expected a stationary start")
        now = dict(
            dof_pos=physical.qpos[sdk.q][None],
            root_quat_w=physical.qpos[3:7][None],
            root_pos_w=physical.qpos[:3][None],
        )
        query = initial_features(now, self.span)
        ordered = [OWN, *sorted(self.library, key=lambda k: (np.linalg.norm(self.examples[k] - query), k))]
        ranking = {}
        if mode == "neighbors":
            ordered, ranking = ordered_votes(
                query, ordered, self.signatures, self.labels, row.get("subject"), source_interval(row)[0]
            )
        cache = {}

        def ref(name):
            if name not in cache:
                r = target if name == OWN else align_reference(self.references[name], now)[0]
                cache[name] = final_pose_hold(r), len(r["future"])
            return cache[name]

        def predict(name):
            full, _ = ref(name)
            sim = simulate(sdk, self.cfg, actor, full, c["delay_ms"] // 20, steps=PREVIEW_TICKS)
            np.testing.assert_array_equal(state, sdk.actual_initial)
            return dict(completed=sim["completed"], survival_s=sim["survival_s"])

        name, forecasts = choose(ordered, predict)
        if not forecasts[-1]["completed"]:
            name = OWN
        full, length = ref(name)

        def execute(policy):
            result = measure_hold(sdk, self.cfg, StandHandoff(policy, None, length), full, c["delay_ms"])
            np.testing.assert_array_equal(state, sdk.actual_initial)
            return dict(
                **{k: c[k] for k in ("clip", "seed", "delay_ms", "damping", "controller", "start_frame")}, **result
            )

        trial = execute(actor)
        if name == OWN and any(
            trial[f] != c[f] for f in ("source_recovered", "strict_hold", "first_failure", "survival_s")
        ):
            raise ValueError("The requested command differs from its archived physical run")
        if forecasts[-1]["completed"] and trial["survival_s"] < PREVIEW_TICKS * 0.02:
            raise ValueError("Physical forecast and execution differ")
        return dict(
            command=key if name == OWN else name,
            ranking=ranking,
            forecasts=forecasts,
            executed=trial,
            control_same_command=execute(control),
        )


def cross_score(records):
    by = {ms: dict(requested=0, previous=0, executed=0) for ms in DELAYS}
    gains, losses, lost_previous, people = [], [], [], set()
    for r in records:
        names = ("requested", "previous", "executed")
        holds = {n: robust([c[n] for c in r["cases"]]) for n in names}
        for c in r["cases"]:
            for n in names:
                by[c[n]["delay_ms"]][n] += int(loaded_hold(c[n]))
        if holds["executed"] and not holds["requested"]:
            gains.append(r["key"])
            people.add(r["subject"])
        if holds["requested"] and not holds["executed"]:
            losses.append(r["key"])
        if holds["previous"] and not holds["executed"]:
            lost_previous.append(r["key"])
    return dict(
        gained=gains,
        lost=losses,
        lost_previous=lost_previous,
        gained_people=sorted(people),
        by_delay=by,
        eligible=(
            len(people) >= 2
            and not losses
            and not lost_previous
            and all(v["executed"] > v["requested"] and v["executed"] >= v["previous"] for v in by.values())
        ),
    )


@torch.inference_mode()
def run(work, control_work, matrix, capture, motor_audit, output, validation_panel=None, cross_result=None):
    from pm01 import floor_demonstrated_commands as collection

    torch.set_num_threads(1)
    if output.exists():
        raise FileExistsError(output)
    examples, manifest = check_examples(work, capture, motor_audit)
    b = read(matrix)
    inputs = b["inputs"]
    if (
        b["split"] != "train"
        or b["independent_test_used"]
        or inputs["implementation"] != digest(collection.__file__)
        or inputs["teacher"] != digest(work / "teacher/last.pt")
        or inputs["control"] != digest(control_work / "teacher/last.pt")
        or inputs["control"] != manifest["teacher"]
        or inputs["capture"] != digest(capture)
        or inputs["motor_audit"] != digest(motor_audit)
        or b["preview_ticks"] != PREVIEW_TICKS
    ):
        raise ValueError("Routing labels must come from the matched frozen training bank")
    lookup = {r["key"]: r for r in b["records"]}
    train = work / "lying-training-panel.json"
    if inputs["panel"] != digest(train) or len(lookup) != len(b["records"]):
        raise ValueError("Training cohort changed")
    tr = {r["key"]: r for r in read(train)["motions"] if r["key"] in lookup and r["split"] == "train"}
    if tr.keys() != lookup.keys():
        raise ValueError("Missing training rows")
    labels = {}
    transferable = set()
    for k, r in lookup.items():
        supported = [j for j, cs in r["scans"].items() if robust(cs)]
        if robust([c["original"] for c in r["routes"]]):
            supported.append(OWN)
        elif supported:
            transferable.add(r["subject"])
        labels[k] = dict(person=r["subject"], source=r["source"], supported=supported)
    mode = "original_first" if b["summary"]["eligible_for_command_validation"] else "neighbors"
    result = dict(
        matrix=digest(matrix),
        implementation=digest(__file__),
        mode=mode,
        independent_test_used=False,
        gpu_seconds=0,
        preview_ticks=PREVIEW_TICKS,
    )
    if mode == "neighbors" and len(transferable) < 2:
        raise ValueError("The offline training scans did not yield witnesses across two additional people")
    if validation_panel:
        if mode == "neighbors":
            prior = read(cross_result) if cross_result else {}
            if (
                prior.get("matrix") != digest(matrix)
                or prior.get("implementation") != digest(__file__)
                or prior.get("split") != "train"
                or not prior["summary"]["eligible"]
            ):
                raise ValueError("The cross-person training gate has not passed")
        targets = {r["key"]: r for r in read(validation_panel)["motions"] if r["split"] == "validation"}
        if not targets:
            raise ValueError("Empty validation panel")
        training_people = {r["subject"] for r in tr.values()} | {
            r[f] for r in examples for f in ("subject", "donor_subject")
        }
        training_sources = {r["source"] for r in tr.values()} | {
            r[f] for r in examples for f in ("source", "donor_source")
        }
        if (
            any(
                r.get("subject") in training_people or source_interval(r)[0] in training_sources
                for r in targets.values()
            )
            or targets.keys() & tr.keys()
        ):
            raise ValueError("Validation overlaps the training people or sources")
        steps = (1800, 2400)
    else:
        if mode != "neighbors":
            raise ValueError("Original-first already qualified; use its fixed validation")
        targets = tr
        steps = (2400,)
    cfg = settings()
    library = [r["key"] for r in examples]
    refs = load_floor_references(cfg, list((tr | targets).values()) + examples)
    planner = RecoveryCommands(cfg, refs, library, labels)
    result.update(split="validation" if validation_panel else "train", checkpoints={})
    for step in steps:
        actor_path, control_path = (p / f"teacher/update-{step}.pt" for p in (work, control_work))
        actor, control = (load_actor(p, student=False) for p in (actor_path, control_path))
        if validation_panel:
            group, trace = next(
                (g, p)
                for g in ("bones", "lafan")
                if (p := read(work / f"sdk/{g}-{step}.json"))["plan"] == digest(validation_panel)
            )
            comp = read(control_work / f"sdk/{group}-{step}.json")
            if (
                trace["split"] != "validation"
                or trace["teacher"] != digest(actor_path)
                or comp["plan"] != trace["plan"]
                or comp["teacher"] != digest(control_path)
            ):
                raise ValueError("Wrong held-out controls")
            native = {k: [c for c in trace["cases"] if c["clip"] == k] for k in targets}
        records = []
        for key, row in targets.items():
            if validation_panel:
                conditions = [(c, None) for c in native[key]]
            else:
                conditions = [
                    (
                        dict(clip=key, start_frame=0, damping="sdk", controller="teacher", **z["original"]),
                        z["executed"],
                    )
                    for z in lookup[key]["routes"]
                ]
            cases = []
            for c, previous in conditions:
                trial = planner.score(row, c, mode, actor, control)
                cases.append(dict(requested=c, previous=previous, **trial))
            records.append(dict(key=key, subject=row.get("subject"), cases=cases))
            write(output.with_suffix(".partial.json"), dict(step=step, records=records))
        if validation_panel:
            panel = read(validation_panel)
            observed = dict(cases=[c["executed"] for r in records for c in r["cases"]])
            matched = dict(cases=[c["control_same_command"] for r in records for c in r["cases"]])

            def counts(report, base):
                return dict(
                    **compare(report, panel, "teacher", base, "teacher"),
                    regional=measured_support(report, panel, "teacher"),
                )

            summary = dict(
                command=counts(observed, trace),
                native=counts(trace, trace),
                control_native=counts(comp, comp),
                control_same_command=counts(matched, comp),
            )
            result.update(panel=digest(validation_panel), group=group)
        else:
            summary = cross_score(records)
            result["summary"] = summary
        result["checkpoints"][step] = dict(
            teacher=digest(actor_path), control=digest(control_path), records=records, summary=summary
        )
    write(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "work",
        "control-work",
        "matrix",
        "capture",
        "motor-audit",
        "output",
        "validation-panel",
        "cross-result",
    ):
        p.add_argument("--" + k, type=Path, required=k not in ("validation-panel", "cross-result"))
    run(**vars(p.parse_args()))
