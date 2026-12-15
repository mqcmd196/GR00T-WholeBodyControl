import csv
import json

import pytest

from pm01.bones_catalog import actor_split, build, records


def sample(name="a", person="A100"):
    return dict(actor_uid=person, take_actor=person, take_name="sit", filename=name,
                move_g1_path=f"g1/csv/240101/{name}.csv", category="floor", package="motion",
                is_mirror="False", move_duration_frames="242")


def test_split_groups_mirrors_and_keeps_absent_rows(tmp_path):
    rows = [sample(), dict(sample("b"), is_mirror="True")]
    csv_path = tmp_path / "seed.csv"
    with csv_path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    motion = tmp_path / rows[0]["move_g1_path"]
    motion.parent.mkdir(parents=True)
    motion.touch()
    out = tmp_path / "catalog.json"
    build(csv_path, tmp_path, out)
    first, second = json.loads(out.read_text())
    assert first["split"] == second["split"] == "validation"
    assert actor_split("A234") == "train"
    assert first["locally_available"] and not second["locally_available"]
    assert second["mirrored"] and not first["mirrored"]
    with pytest.raises(FileExistsError):
        build(csv_path, tmp_path, out)


def test_catalog_rejects_duplicate_unsafe_or_mismatched_actor():
    for rows in ([sample(), sample()], [dict(sample(), take_actor="A005")],
                 [dict(sample(), move_g1_path="../file.csv")], [sample(person=" ")]):
        with pytest.raises(ValueError):
            list(records(rows, set()))
