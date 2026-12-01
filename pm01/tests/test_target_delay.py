import pytest
import torch

from pm01.delay import TargetDelay


@pytest.mark.parametrize("uniform,edges", [(False, (0.5, 0.8)), (True, (1 / 3, 2 / 3))])
def test_episode_delay_and_control_frame_counts(uniform, edges):
    measured = torch.zeros(48, 2)
    delay = TargetDelay(measured, 13, uniform=uniform)
    delay.reset()
    rng = torch.Generator().manual_seed(13)
    draws = torch.rand(48, 1, generator=rng)
    ticks = (draws >= edges[0]).long() + (draws >= edges[1]).long()
    assert torch.equal(delay.ticks, ticks)
    expected_counts = torch.bincount(ticks.flatten(), minlength=3)
    for step in range(1, 4):
        target = torch.full_like(measured, float(step))
        delay.apply(target, measured)
        assert torch.equal(target, (step - ticks).clamp_min(0).expand_as(target))
    delay.reset(torch.tensor([1, 5]))
    assert torch.equal(delay.ticks[6:], ticks[6:])
    if uniform:
        assert torch.equal(delay.frame_counts, 3 * expected_counts)
        delay.apply(torch.ones_like(measured), measured)
        assert torch.equal(delay.frame_counts, 3 * expected_counts + torch.bincount(
            delay.ticks.flatten(), minlength=3
        ))
    else:
        assert delay.frame_counts is None
