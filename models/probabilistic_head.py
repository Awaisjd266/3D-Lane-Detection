"""Laplace b is a scale parameter, not a standard deviation (std=sqrt(2)*b)."""
from torch import nn
from torch.nn.functional import softplus
from .deterministic_head import DeterministicHead


class ProbabilisticHead(DeterministicHead):
    def __init__(self, dimension, min_scale):
        super().__init__(dimension)
        self.scale = nn.Linear(dimension, 3)
        self.min_scale = min_scale

    def forward(self, points):
        out = super().forward(points)
        out['b_normalized'] = softplus(self.scale(points).float()) + self.min_scale
        return out
