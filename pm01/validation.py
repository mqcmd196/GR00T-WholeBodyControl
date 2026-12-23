"""Select a checkpoint on held-out simulation trajectories and export the controller."""

import joblib
import numpy as np
import torch
import wandb

from pm01.evaluate import evaluate
from pm01.models import build
from pm01.paths import DATA, digest, write


class Export(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, x):
        token = torch.cat([torch.ones_like(x[:, :1]), x[:, :630]], -1)
        return self.actor(
            {"actor_obs": x[:, 630:].unsqueeze(1), "tokenizer": token.unsqueeze(1)}
        ).squeeze(1)


@torch.inference_mode()
def export_robot_reference(actor, path):
    wrapper = Export(actor).eval()
    compiled = torch.jit.trace(wrapper, torch.zeros(1, 1410))
    compiled.save(str(path))
    samples = torch.randn((3, 1410), generator=torch.Generator().manual_seed(91))
    torch.testing.assert_close(torch.jit.load(str(path))(samples), wrapper(samples))


@torch.inference_mode()
def finish(work, group, project, no_wandb, *, distill_report=None):
    from pm01.verify_recipe import verified_distillation

    torch.set_num_threads(1)
    if distill_report is None:
        data = joblib.load(DATA / "validation.pkl")
        stages = ("distill", "finetune")
    else:
        raw, validated = verified_distillation(work, distill_report)
        stages = ("distill",)
    actor = build(True).eval()
    results = {}
    for stage in stages:
        path = work / stage / "last.pt"
        actor.load_state_dict(
            torch.load(path, weights_only=True, map_location="cpu", mmap=True)["policy"]
        )
        cases = evaluate(actor, data) if distill_report is None else validated["cases"]
        score = (
            sum(row["completed"] for row in cases),
            float(np.mean([row["survival_s"] for row in cases])),
        )
        results[stage] = dict(checkpoint_sha256=digest(path), score=score, cases=cases)
    selected = max(results, key=lambda s: results[s]["score"])
    actor.load_state_dict(
        torch.load(work / selected / "last.pt", weights_only=True, map_location="cpu", mmap=True)[
            "policy"
        ]
    )
    out = work / "evaluation"
    out.mkdir(exist_ok=True)
    export_robot_reference(actor, out / "pm01.pt")
    report = dict(
        selected=selected,
        validation=results,
        independent_test_used=False,
        export_sha256=digest(out / "pm01.pt"),
    )
    if distill_report is not None:
        (out / "distill-sdk.json").write_bytes(raw)
        report.update(finetune_skipped=True, standalone_sha256=digest(out / "distill-sdk.json"))
    with wandb.init(
        project=project,
        group=group,
        name="pm01-sdk-validation",
        dir=str(out),
        mode="disabled" if no_wandb else "online",
    ) as run:
        for name, entry in results.items():
            run.summary[name + "/completed"], run.summary[name + "/mean_seconds"] = entry["score"]
        if distill_report is not None:
            run.summary["finetune_skipped"] = True
            if not no_wandb:
                run.save(str(out / "distill-sdk.json"), base_path=str(out), policy="now")
        write(out / "results.json", report)
        if not no_wandb:
            run.save(str(out / "results.json"), base_path=str(out), policy="now")
        write(
            out / "complete.json",
            dict(selected=selected, url=run.url, results_sha256=digest(out / "results.json")),
        )
