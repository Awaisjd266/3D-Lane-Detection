"""Laplace NLL averaged over valid scalar coordinates."""
import torch


def valid_mask(target, valid):
    return valid.bool() & torch.isfinite(target).all(-1)


def laplace_loss(mu: torch.Tensor, b: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    mask = valid_mask(target, valid)
    if not mask.any():
        return mu.sum() * 0
    m, scale, gt = mu[mask].float(), b[mask].float(), target[mask].float()
    if not torch.isfinite(m).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Nonfinite prediction or nonpositive Laplace scale')
    return ((gt-m).abs() / scale + torch.log(2*scale)).mean()


def masked_l1(mu, target, valid):
    mask = valid_mask(target, valid)
    return (mu[mask] - target[mask]).abs().mean() if mask.any() else mu.sum() * 0
