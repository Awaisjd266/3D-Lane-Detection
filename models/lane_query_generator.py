"""Factorized lane-instance and point embeddings with learnable 2D references."""
import torch
from torch import nn


class LaneQueries(nn.Module):
    def __init__(self, queries, points, dimension):
        super().__init__()
        self.lanes = nn.Embedding(queries, dimension)
        self.points = nn.Embedding(points, dimension)
        x = torch.linspace(.1, .9, queries)[:, None].expand(queries, points)
        y = torch.linspace(.9, .15, points)[None, :].expand(queries, points)
        self.references = nn.Parameter(torch.logit(torch.stack([x, y], -1)))

    def forward(self, batch):
        q = self.lanes.weight[:, None] + self.points.weight[None, :]
        return q[None].expand(batch, -1, -1, -1), self.references.sigmoid()[None].expand(batch, -1, -1, -1)
