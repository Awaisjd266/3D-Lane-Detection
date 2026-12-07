import torch
from losses.projection_loss import projection_loss
from losses.smoothness_loss import smoothness_loss


def test_projection_supervision_and_smoothness_gradients():
    mu = torch.tensor([[[1., 10., -1.], [2., 20., -1.], [4., 30., -1.]]], requires_grad=True)
    # Maps canonical right/forward/up to standard camera image axes.
    P = torch.tensor([[100., 50., 0.], [0., 50., -100.], [0., 1., 0.]])
    uv = torch.tensor([[[60., 60.], [60., 55.], [63.3333, 53.3333]]])
    valid = torch.ones(1, 3, dtype=torch.bool)
    loss = projection_loss(mu, uv, valid, P) + smoothness_loss(mu, valid)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(mu.grad).all() and mu.grad.abs().sum() > 0
