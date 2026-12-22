"""Bound one Isaac teacher invocation while retaining the recipe's cumulative target."""


def teacher_target(total, until, backend, through):
    if until is None:
        return total
    if backend != "isaac" or through != "teacher":
        raise ValueError("--teacher-until requires --backend isaac --through teacher")
    if not 0 < until <= total:
        raise ValueError("--teacher-until must be positive and at most the recipe's teacher updates")
    return until


def stage_marker(stage, stop, total):
    if stop == total:
        return "complete.json"
    if stage != "teacher" or not 0 < stop < total:
        raise ValueError("Only the Isaac teacher supports an intermediate stopping point")
    return f"segment-{stop}.json"


def record_end(folder, step, url, segment, total):
    from pm01.paths import digest, write

    if segment is None:
        write(folder / "complete.json", dict(updates=step, wandb_url=url))
        return
    if step != segment or not 0 < segment < total:
        raise RuntimeError(f"Teacher ended at {step}, expected intermediate update {segment} of {total}")
    write(
        folder / stage_marker("teacher", segment, total),
        dict(updates=step, target=total, wandb_url=url, checkpoint_sha256=digest(folder / "last.pt")),
    )
