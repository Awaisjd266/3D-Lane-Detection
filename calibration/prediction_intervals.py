"""Physical-unit intervals. Infinite finite-sample quantiles remain unbounded."""
import math
import torch


def prediction_intervals(mu: torch.Tensor, b: torch.Tensor, q: float) -> tuple[torch.Tensor, torch.Tensor]:
    if (b <= 0).any() or not torch.isfinite(b).all() or q < 0 or math.isnan(q):
        raise ValueError('Positive finite scales and nonnegative quantile required')
    return mu - q*b, mu + q*b
