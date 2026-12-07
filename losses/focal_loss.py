"""Numerically stable binary sigmoid focal classification loss."""
import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def focal_loss(logits, target, alpha=.25, gamma=2.):
    ce = binary_cross_entropy_with_logits(logits.float(), target.float(), reduction='none')
    p = logits.float().sigmoid()
    pt = torch.where(target.bool(), p, 1-p)
    at = torch.where(target.bool(), alpha, 1-alpha)
    return (at * (1-pt).pow(gamma) * ce).mean()
