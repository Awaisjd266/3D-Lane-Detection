"""Optional 2D binary-mask pretraining; saves only reusable backbone parameters."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.utils.data import DataLoader
from common import load_config, device_for
from models import LaneModel
from datasets.pretraining_2d import Lane2DDataset
from training.seed import seed_everything


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', required=True)
    p.add_argument('--root', required=True); p.add_argument('--annotations', required=True)
    p.add_argument('--format', required=True, choices=['culane', 'tusimple', 'bdd100k']); p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--output', default='outputs/2d_backbone.pth')
    a = p.parse_args()
    if Path(a.output).exists(): raise FileExistsError(a.output)
    seed_everything(42); cfg = load_config(a.config); device = device_for(cfg['training']['device'])
    model = LaneModel(cfg['model']).to(device)
    head = nn.Conv2d(cfg['model']['dimension'], 1, 1).to(device)
    optimizer = torch.optim.AdamW([*model.backbone.parameters(), *model.fpn.parameters(), *head.parameters()], lr=cfg['training']['learning_rate'])
    ds = Lane2DDataset(a.root, a.annotations, a.format, cfg['dataset']['resolution'])
    for epoch in range(a.epochs):
        model.train(); total = 0
        for image, mask in DataLoader(ds, batch_size=cfg['training']['micro_batch'], shuffle=True):
            logits = head(model.fpn(model.backbone(image.to(device)))[0])
            logits = torch.nn.functional.interpolate(logits, mask.shape[-2:], mode='bilinear', align_corners=False)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, mask.to(device))
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); total += float(loss.detach())
        print({'epoch': epoch, 'mask_bce_sum': total})
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'backbone': model.backbone.state_dict(), 'supervision': '2D binary lane masks only', 'backbone_name': cfg['model']['backbone']}, a.output)
