"""Learn one simulated get-up teacher from successful primary and recovery trajectories."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pm01.eval_sdk_getup import StandCommand, evaluate, getup_observation, selection_rank
from pm01.evaluate import settings
from pm01.floor_start_probe import load_floor_references
from pm01.paths import digest, read, write
from pm01.prepare_sdk_getup import robot
from pm01.roll_to_knee import PREP
from pm01.sdk_getup_policy import sdk_action
from pm01.sdk_getup_preview import load_teacher
from pm01.sdk_getup_start_selector import FIT_SEEDS

PROBE_SEEDS = range(8765000, 8765004)
STEPS = (0, 150, 300, 450, 600)


def target_error(desired, target, lower, upper):
    """Respect motor saturation without forcing already correct saturated outputs inward."""
    diff = desired - target
    return torch.where(
        target <= lower + 1e-6, diff.clamp_min(0), torch.where(target >= upper - 1e-6, diff.clamp_max(0), diff)
    )


class Capture(StandCommand):
    def __init__(self, acting, expert, boundary, native_end):
        super().__init__(acting, boundary, native_end)
        self.expert = expert
        self.states = []
        self.targets = []

    def at(self, obs, ref, t, data, sdk):
        self.states.append(getup_observation(sdk, data, self.previous, 85))
        if self.expert is self.net:
            action = super().at(obs, ref, t, data, sdk)
            target = action.numpy()
        else:
            x = getup_observation(sdk, data, self.previous, self.expert.actor[0].in_features)
            target = sdk_action(sdk, self.expert.actor(torch.from_numpy(x)).numpy())
            action = super().at(obs, ref, t, data, sdk)
        self.targets.append((target * sdk.scale).astype(np.float32))
        return action


class Samples:
    def __init__(self, sequences):
        self.states = torch.from_numpy(np.concatenate([s for _, s, _ in sequences]))
        self.targets = torch.from_numpy(np.concatenate([y for _, _, y in sequences]))
        self.lengths = np.asarray([len(y) for _, _, y in sequences])
        self.offsets = np.cumsum(self.lengths) - self.lengths
        self.primary = np.array([i == 0 for i, _, _ in sequences])
        if (
            not self.primary.any()
            or self.primary.all()
            or self.states.shape != (len(self.targets), 85)
            or self.targets.shape[1] != 24
            or not torch.isfinite(self.states).all()
            or not torch.isfinite(self.targets).all()
        ):
            raise ValueError("Expected finite paired observations and motor targets from both groups")

    def draw(self, rng, per_group):
        rows = np.concatenate(
            [rng.choice(np.flatnonzero(group), size=per_group) for group in (self.primary, ~self.primary)]
        )
        ticks = self.offsets[rows] + rng.integers(self.lengths[rows])
        return self.states[ticks], self.targets[ticks]


@torch.inference_mode()
def collect(sdk, cfg, nets, refs, ends, rows, learner, work):
    name = "demonstrations" if learner is None else "learner"
    samples = []
    manifest = []
    for item in rows:
        if not any(item["labels"]):
            continue
        key = item["key"]
        donor = item["labels"].index(True)
        source = nets[donor]
        arch = item["outcomes"][donor]
        actor = Capture(source if learner is None else learner, source, ends[key], len(refs[key]["future"]))
        out = evaluate(sdk, cfg, None, refs[key], item["seed"], ends[key], controller=actor)
        if out["reset"] != arch["reset"] or (learner is None and out != arch):
            raise ValueError(f"Physical demonstration or start differs for {key}/{item['seed']}")
        x, y = np.asarray(actor.states), np.asarray(actor.targets)
        samples.append((donor, x, y))
        manifest.append(
            dict(key=key, seed=item["seed"], donor=donor, frames=len(y), reset=out["reset"], outcome=out)
        )
        write(work / "progress.json", dict(stage=name, trajectories=len(samples)))
    pack = Samples(samples)
    path = work / (name + ".npz")
    with path.open("xb") as fp:
        np.savez_compressed(
            fp,
            states=pack.states.numpy(),
            targets=pack.targets.numpy(),
            lengths=pack.lengths,
            primary=pack.primary,
        )
    write(work / (name + ".json"), dict(data=digest(path), frames=len(pack.targets), trajectories=manifest))
    return pack


@torch.inference_mode()
def probe(sdk, cfg, net, refs, ends, rows, knees):
    roll = []
    knee = []
    cases = []
    for row in rows:
        key = row["key"]
        for seed in PROBE_SEEDS:
            c = evaluate(sdk, cfg, net, refs[key], seed, ends[key])
            (knee if key in knees else roll).append(c)
            cases.append(dict(key=key, seed=seed, case=c))
    return dict(rank=list(selection_rank(roll, knee)), cases=cases)


def optimize(net, opt, rng, banks, lower, upper):
    n = 128 // len(banks)
    pairs = [bank.draw(rng, n) for bank in banks]
    x = torch.cat([i for i, _ in pairs])
    y = torch.cat([i for _, i in pairs])
    loss = target_error(net.actor(x), y, lower, upper).square().mean()
    if not torch.isfinite(loss):
        raise ValueError("Non-finite imitation loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.actor.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


@torch.inference_mode()
def reported(sdk, cfg, net, refs, ends, previous, primary, step):
    cases = []
    for row in previous:
        key = row["key"]
        seed = row["seed"]
        roll = row["group"] == "roll"
        c = evaluate(sdk, cfg, net, refs[key], seed, ends[key])
        if c["reset"] != row["reset"]:
            raise ValueError("Changed paired reset")
        if step == 0:
            old = primary["results"][key]["cases"] if roll else primary["knee"][key]
            arch = next(q for q in old if q["seed"] == seed)
            if any(arch[k] != value for k, value in c.items()):
                raise ValueError("Primary did not reproduce")
        cases.append(dict(key=key, person=row["subject"], group=row["group"], prior=row["prior"], case=c))
    knees = [r for r in cases if r["group"] == "knee"]
    rolls = [r for r in cases if r["group"] == "roll"]
    if len(knees) != 12 or len(rolls) != 16 or len({(r["key"], r["case"]["seed"]) for r in cases}) != 28:
        raise ValueError("Incomplete regression panel")
    people = sorted(
        {r["person"] for r in rolls if all(s["case"]["task_hold"] for s in rolls if s["key"] == r["key"])}
    )
    losses = [[r["key"], r["case"]["seed"]] for r in rolls if any(r["prior"]) and not r["case"]["task_hold"]]
    return dict(
        cases=cases,
        people=people,
        losses=losses,
        roll_loaded=sum(r["case"]["task_hold"] for r in rolls),
        roll_boundary=sum(r["case"]["hold"]["source_recovered"] for r in rolls),
        native=sum(r["case"]["native_hold"] for r in rolls),
        knee_strict=sum(r["case"]["strict_hold"] for r in knees),
        reserved_loaded=sum(r["case"]["task_hold"] for r in rolls if r["person"] == "A416"),
    )


def run(teachers, source, assignment, roll_panel, knee_panel, previous, work, preflight=False):
    if (work / ("preflight.json" if preflight else "progress.json")).exists():
        raise FileExistsError(work)
    torch.set_num_threads(1)
    torch.manual_seed(792361)
    rng = np.random.default_rng(792361)
    nets = [load_teacher(p) for p in teachers]
    student = load_teacher(teachers[0])
    spec = read(teachers[0] / "dataset.json")
    if (spec["roll_panel"], spec["knee_panel"]) != (digest(roll_panel), digest(knee_panel)):
        raise ValueError("Changed development panels")
    knees = set(spec["knee_keys"])
    panel = read(roll_panel)["motions"] + [r for r in read(knee_panel)["motions"] if r["key"] in knees]
    fit = [r for r in panel if r["key"] in knees or r["key"] in spec["fit"]]
    cfg = settings()
    sdk = robot(cfg)
    refs = load_floor_references(cfg, panel)
    donors = read(assignment)["assigned"]
    ends = {k: len(refs[k]["future"]) if k in knees else PREP + len(refs[donors[k]]["future"]) for k in refs}
    receipt = read(source / "verified.json")
    rows = read(source / "fit-rows.json")
    weights = [read(p / "selection.json")["sha256"] for p in teachers]
    if (
        receipt["files"]["fit-rows.json"] != digest(source / "fit-rows.json")
        or weights != read(source / "fit.json")["teachers"]
    ):
        raise ValueError("Frozen demonstrations or source teachers differ")
    allowed = {(r["key"], r["subject"], s) for r in fit for s in FIT_SEEDS}
    if (
        len(rows) != len(allowed)
        or {(r["key"], r["person"], r["seed"]) for r in rows} != allowed
        or len({r["reset"] for r in rows}) != len(rows)
        or any(r["subject"] == "A416" or r["split"] != "train" for r in fit)
    ):
        raise ValueError("Unapproved or missing training starts")
    for row in rows:
        metric = "strict_hold" if row["key"] in knees else "task_hold"
        if row["labels"] != [out[metric] for out in row["outcomes"]]:
            raise ValueError("Incorrect physical labels")
    counts = Counter(r["labels"].index(True) for r in rows if any(r["labels"]))
    lo, hi = sdk.limits
    lower = torch.tensor(np.maximum(lo - sdk.offset, -20 * sdk.scale), dtype=torch.float32)
    upper = torch.tensor(np.minimum(hi - sdk.offset, 20 * sdk.scale), dtype=torch.float32)
    opt = torch.optim.Adam(student.actor.parameters(), lr=1e-4)
    if preflight:
        subset = [
            next(r for r in rows if any(r["labels"]) and r["labels"].index(True) == i) for i in range(len(nets))
        ]
        demos = collect(sdk, cfg, nets, refs, ends, subset, None, work)
        before = [p.detach().clone() for p in student.actor.parameters()]
        loss1 = optimize(student, opt, rng, [demos], lower, upper)
        seen = collect(sdk, cfg, nets, refs, ends, subset, student, work)
        loss2 = optimize(student, opt, rng, [demos, seen], lower, upper)
        if not any(not torch.equal(a, b) for a, b in zip(before, student.actor.parameters(), strict=True)):
            raise ValueError("Actor did not update")
        write(
            work / "preflight.json",
            dict(reproduced=4, learner_labels=4, loss=[loss1, loss2], counts=counts, weights=weights),
        )
        return
    demos = collect(sdk, cfg, nets, refs, ends, rows, None, work)
    banks = [demos]
    scores = {}
    losses = []
    checkpoints = {}
    for step in range(STEPS[-1] + 1):
        if step:
            losses.append(optimize(student, opt, rng, banks, lower, upper))
        if step in STEPS:
            path = work / f"actor-{step}.pt"
            torch.save(student.state_dict(), path)
            checkpoints[str(step)] = digest(path)
            result = probe(sdk, cfg, student, refs, ends, fit, knees)
            write(work / f"probe-{step}.json", result)
            scores[step] = result["rank"]
            write(work / "progress.json", dict(stage="fit", updates=step, rank=scores[step]))
            if step == 300:
                banks.append(collect(sdk, cfg, nets, refs, ends, rows, student, work))
    selected = max(STEPS, key=lambda s: scores[s])
    write(
        work / "selection.json",
        dict(
            step=selected,
            ranks=scores,
            checkpoints=checkpoints,
            selection_seeds=list(PROBE_SEEDS),
            updates=len(losses),
            loss=losses,
            donors=counts,
            primary=weights[0],
        ),
    )
    prev = read(previous)["cases"]
    hashes = {r["reset"] for r in rows}
    probe_hashes = {r["case"]["reset"] for r in read(work / "probe-0.json")["cases"]}
    if (
        len(probe_hashes) != 36
        or hashes & probe_hashes
        or any(r["reset"] in hashes | probe_hashes or r["seed"] in set(FIT_SEEDS) | set(PROBE_SEEDS) for r in prev)
    ):
        raise ValueError("Fitting, selection, and reporting starts overlap")
    primary = read(teachers[0] / "score.json")
    reports = {}
    for step in sorted({0, selected, STEPS[-1]}):
        ck = work / f"actor-{step}.pt"
        if digest(ck) != checkpoints[str(step)]:
            raise ValueError("Changed checkpoint")
        student.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        reports[str(step)] = reported(sdk, cfg, student, refs, ends, prev, primary, step)
    final = reports[str(selected)]
    eligible = bool(
        selected
        and scores[selected] > scores[0]
        and final["knee_strict"] == 12
        and not final["losses"]
        and len(final["people"]) >= 2
        and "A416" in final["people"]
    )
    write(
        work / "audit.json",
        dict(
            reports=reports,
            selection=digest(work / "selection.json"),
            eligible=eligible,
            delay_ms=0,
            independent_test_used=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teachers", type=Path, nargs=4, required=True)
    for name in ("source", "assignment", "roll-panel", "knee-panel", "previous", "work"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(**vars(parser.parse_args()))
