import pytest
import torch
from losses.laplace_loss import laplace_loss
from losses.total_loss import LaneLoss
from models import LaneModel


def test_laplace_mask_and_gradient():
    mu = torch.zeros(2, 3, requires_grad=True)
    gt = torch.tensor([[1., 1., 1.], [float('nan')]*3])
    b = torch.ones_like(mu, requires_grad=True)
    loss = laplace_loss(mu, b, gt, torch.tensor([True, False]))
    assert loss.item() == pytest.approx(1 + torch.log(torch.tensor(2.)).item())
    loss.backward()
    assert torch.isfinite(mu.grad).all() and mu.grad[1].sum() == 0
    assert torch.isfinite(b.grad).all() and b.grad[1].sum() == 0


def test_small_scale_is_finite():
    mu = torch.zeros(1, 3, requires_grad=True)
    b = torch.full_like(mu, 1e-6, requires_grad=True)
    loss = laplace_loss(mu, b, torch.ones_like(mu), torch.ones(1, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(b.grad).all()


def test_full_loss_backward(cfg, target):
    model = LaneModel(cfg['model'])
    loss, terms = LaneLoss(cfg)(model(torch.randn(1, 3, 64, 96)), [target])
    loss.backward()
    assert torch.isfinite(loss)
    assert model.head.scale.weight.grad.abs().sum() > 0


def test_empty_targets_and_optional_supervision(cfg, target):
    model = LaneModel(cfg['model']); out = model(torch.randn(1, 3, 64, 96))
    empty = {**target, 'points': target['points'][:0], 'valid': target['valid'][:0], 'visibility': target['visibility'][:0]}
    loss, terms = LaneLoss(cfg)(out, [empty])
    assert torch.isfinite(loss) and terms['geometry'] == 0
    cfg['loss']['projection'] = 1
    with pytest.raises(ValueError, match='measured'):
        LaneLoss(cfg)(out, [target])
