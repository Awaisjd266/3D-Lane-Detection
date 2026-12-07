"""Detached Hungarian matching with normalized L1, class and visibility cost."""
import torch
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def match_lanes(prediction, target, scale, offset, weights=None, candidates=None):
    weights = weights or {'classification': 1., 'geometry': 5., 'visibility': 1.}
    mu = prediction['mu_normalized']
    ids = torch.arange(len(mu), device=mu.device) if candidates is None else candidates
    gt = target['points'].to(mu.device)
    mask = target['valid'].to(mu.device) & torch.isfinite(gt).all(-1)
    if len(gt) > len(mu) and candidates is None:
        raise ValueError('More target lanes than model queries')
    eligible = mask.any(-1).nonzero().flatten()
    if not len(eligible) or not len(ids):
        return ids[:0], ids[:0]
    gt = (gt - offset) / scale
    cost = mu.new_zeros(len(ids), len(eligible))
    for col, lane in enumerate(eligible):
        v = mask[lane]
        geo = (mu[ids][:, v] - gt[lane, v]).abs().mean((1, 2))
        vis = torch.nn.functional.binary_cross_entropy_with_logits(prediction['visibility_logits'][ids].float(), target['visibility'][lane].to(mu.device).expand(len(ids), -1), reduction='none').mean(-1)
        cost[:, col] = weights['geometry'] * geo + weights['visibility'] * vis - weights['classification'] * prediction['existence_logits'][ids].sigmoid()
    if not torch.isfinite(cost).all():
        raise ValueError('Nonfinite Hungarian cost')
    rows, cols = linear_sum_assignment(cost.cpu().numpy())
    return ids[torch.as_tensor(rows, device=mu.device)], eligible[torch.as_tensor(cols, device=mu.device)]
