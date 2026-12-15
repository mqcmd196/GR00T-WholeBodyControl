import numpy as np
import torch

from pm01.sdk_getup_imitation import Samples, target_error


def test_motor_target_loss_preserves_equivalent_saturated_commands_but_corrects_wrong_side():
    desired = torch.tensor([[-2.0, 3.0, -3.0, 3.0, 0.5]], requires_grad=True)
    target = torch.tensor([[-1.0, 1.0, 1.0, -1.0, 0.0]])
    error = target_error(desired, target, -torch.ones(5), torch.ones(5))
    torch.testing.assert_close(error, torch.tensor([[0.0, 0.0, -4.0, 4.0, 0.5]]))
    error.square().sum().backward()
    torch.testing.assert_close(desired.grad, torch.tensor([[0.0, 0.0, -8.0, 8.0, 1.0]]))


def test_primary_and_replacement_draws_do_not_depend_on_length():
    paths = [
        (donor, np.full((length, 85), donor, np.float32), np.full((length, 24), donor, np.float32))
        for donor, length in [(0, 200), (2, 3), (3, 5)]
    ]
    features, labels = Samples(paths).draw(np.random.default_rng(1), 128)
    assert len(features) == 256 and (features[:, 0] == 0).sum() == 128
    torch.testing.assert_close(features[:, 0], labels[:, 0])
