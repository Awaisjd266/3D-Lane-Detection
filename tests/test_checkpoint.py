import torch
from models import LaneModel
from training.seed import seed_everything
from training.checkpoint import save_checkpoint, load_checkpoint


def test_reproducibility_checkpoint(tmp_path, cfg):
    seed_everything(42); first = LaneModel(cfg['model'])
    seed_everything(42); second = LaneModel(cfg['model'])
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    path = tmp_path / 'model.pth'
    save_checkpoint(path, first, config=cfg)
    load_checkpoint(path, second, restore_rng=True)
    first.eval(); second.eval(); x = torch.randn(1, 3, 64, 96)
    with torch.no_grad(): assert torch.equal(first(x)['mu'], second(x)['mu'])
