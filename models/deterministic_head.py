"""Independent baseline head: existence, three coordinates, point visibility."""
from torch import nn


class DeterministicHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.coordinate = nn.Linear(dimension, 3)
        self.visibility = nn.Linear(dimension, 1)
        self.existence = nn.Linear(dimension, 1)

    def forward(self, points):
        return {'mu_normalized': self.coordinate(points), 'visibility_logits': self.visibility(points).squeeze(-1),
                'existence_logits': self.existence(points.mean(2)).squeeze(-1)}
