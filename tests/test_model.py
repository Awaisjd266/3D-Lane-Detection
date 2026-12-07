import pytest
import torch
from models import LaneModel


@pytest.mark.parametrize('backbone', ['resnet34', 'resnet50'])
@pytest.mark.parametrize('kind', ['deterministic', 'probabilistic'])
def test_model_output_and_rgb_gradient(cfg, backbone, kind):
    cfg['model'].update(backbone=backbone, kind=kind)
    model = LaneModel(cfg['model'])
    image = torch.randn(1, 3, 64, 96, requires_grad=True)
    out = model(image)
    assert out['mu'].shape == (1, 3, 5, 3)
    assert out['visibility'].shape == (1, 3, 5)
    assert out['existence'].shape == (1, 3)
    if kind == 'probabilistic': assert (out['b'] > 0).all()
    out['mu'].square().mean().backward()
    assert image.grad is not None and torch.isfinite(image.grad).all() and image.grad.abs().sum() > 0


def test_freezing_and_checkpointing(cfg):
    cfg['model'].update(frozen_stages=2, checkpointing=True)
    model = LaneModel(cfg['model']).train()
    assert not any(p.requires_grad for p in model.backbone.stem.parameters())
    model.backbone.set_frozen_stages(0)
    assert all(p.requires_grad for p in model.backbone.parameters())
    model(torch.randn(1, 3, 64, 96))['mu'].sum().backward()
