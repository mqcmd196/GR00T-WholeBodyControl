import torch

from pm01.floor_demo_dataset import RecordingBatches
from pm01.floor_load_handoff import LoadRelease
from pm01.paths import digest, write


def test_release_requires_upper_load_then_unloading_and_leg_contact():
    release = LoadRelease()
    for tick in range(6):
        release.update(tick, 0, True)
    assert release.release_tick is None
    release.update(6, 0.10, False)
    for tick in range(7, 11):
        release.update(tick, 0, True)
    assert release.release_tick is None
    release.update(11, 0.11, False)
    for tick in range(12, 18):
        release.update(tick, 0, False)
    assert release.release_tick is None
    release.update(18, 0, True)
    release.update(19, 0.2, True)
    assert release.release_tick == 18


def test_equal_recording_counts_and_separate_rng(tmp_path):
    values = torch.arange(7)[:, None]
    torch.save(dict(features=values, target=values + 10, lengths=torch.tensor([2, 5])), tmp_path / "samples.pt")
    write(
        tmp_path / "manifest.json",
        dict(
            samples=digest(tmp_path / "samples.pt"),
            frames=7,
            sources=[dict(key="a", frames=2), dict(key="b", frames=5)],
        ),
    )
    first = RecordingBatches(tmp_path, "cpu", 340)
    twin = RecordingBatches(tmp_path, "cpu", 340)
    rng = torch.get_rng_state()
    for _ in range(3):
        x, y = first.draw(8)
        torch.testing.assert_close(x, twin.draw(8)[0])
        assert (x[:8] < 2).all() and (x[8:] >= 2).all()
        torch.testing.assert_close(y, x + 10)
    torch.testing.assert_close(torch.get_rng_state(), rng)


def test_cross_recording_draw_returns_actual_paired_counts(tmp_path):
    x = torch.arange(7)[:, None]
    torch.save(dict(features=x, target=x - 3, lengths=torch.tensor([1, 6])), tmp_path / "samples.pt")
    write(
        tmp_path / "manifest.json",
        dict(
            samples=digest(tmp_path / "samples.pt"),
            frames=7,
            sources=[dict(key="a", frames=1), dict(key="b", frames=6)],
        ),
    )
    batch = RecordingBatches(tmp_path, "cpu", 12)
    current, targets, ids = batch.draw_across_recordings(36)
    torch.testing.assert_close(targets, current - 3)
    torch.testing.assert_close(ids, (current[:, 0] > 0).long())
    assert 0 < int(ids.sum()) < 36
