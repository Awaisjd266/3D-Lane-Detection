"""Hungarian matched lane losses; unmatched queries supervise background only."""
import torch
from torch import nn
from .focal_loss import focal_loss
from .laplace_loss import laplace_loss, masked_l1
from .visibility_loss import visibility_loss
from .matching import match_lanes
from .smoothness_loss import smoothness_loss
from .projection_loss import projection_loss


class LaneLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.weights = config['loss']
        self.matching_weights = config['matching']
        self.register_buffer('scale', torch.tensor(config['model']['coordinate_scale']))
        self.register_buffer('offset', torch.tensor(config['model']['coordinate_offset']))

    def forward(self, out, targets):
        values = {k: out['mu'].sum() * 0 for k in self.weights}
        batch = len(targets)
        for i, target in enumerate(targets):
            p = {k: v[i] for k, v in out.items()}
            rows, cols = match_lanes(p, target, self.scale, self.offset, self.matching_weights)
            cls = torch.zeros_like(p['existence_logits']); cls[rows] = 1
            values['classification'] += focal_loss(p['existence_logits'], cls) / batch
            if not len(rows):
                continue
            gt = (target['points'].to(self.scale.device)[cols] - self.offset) / self.scale
            valid = target['valid'].to(self.scale.device)[cols]
            mu = p['mu_normalized'][rows]
            geo = laplace_loss(mu, p['b_normalized'][rows], gt, valid) if 'b_normalized' in p else masked_l1(mu, gt, valid)
            values['geometry'] += geo / batch
            values['l1'] += masked_l1(mu, gt, valid) / batch
            values['visibility'] += visibility_loss(p['visibility_logits'][rows], target['visibility'].to(self.scale.device)[cols]) / batch
            if self.weights['smoothness']:
                values['smoothness'] += smoothness_loss(mu, valid) / batch
            if self.weights['projection']:
                if target.get('uv') is None or target.get('projection') is None:
                    raise ValueError('projection loss enabled without corresponding measured 2D point annotations and camera matrix')
                values['projection'] += projection_loss(p['mu'][rows], target['uv'].to(self.scale.device)[cols], valid, target['projection'].to(self.scale.device)) / batch
        total = sum(values[k] * self.weights[k] for k in values)
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite total loss')
        return total, values
