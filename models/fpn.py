"""Lateral, top-down, and 3x3 FPN refinement."""
import torch.nn.functional as F
from torch import nn


class FPN(nn.Module):
    def __init__(self, channels, dimension, levels=3):
        super().__init__()
        if not 1 <= levels <= len(channels):
            raise ValueError('feature_levels must be 1..3')
        self.levels = levels
        self.lateral = nn.ModuleList(nn.Conv2d(c, dimension, 1) for c in channels)
        self.refine = nn.ModuleList(nn.Conv2d(dimension, dimension, 3, padding=1) for _ in channels)

    def forward(self, features):
        xs = [conv(x) for conv, x in zip(self.lateral, features)]
        for i in range(len(xs) - 2, -1, -1):
            xs[i] = xs[i] + F.interpolate(xs[i+1], size=xs[i].shape[-2:], mode='nearest')
        return [conv(x) for conv, x in zip(self.refine, xs)][-self.levels:]
