"""Split conformal order statistics; infinity encoded as JSON null plus flag."""
import math
from collections.abc import Iterable
import numpy as np
from common import write_json
from .nonconformity import aggregate_scores


def conformal_quantile(scores: Iterable[float], alpha: float) -> float:
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    a = np.asarray(list(scores), dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError('Nonempty finite nonnegative scores required')
    k = math.ceil((len(a) + 1) * (1 - alpha))
    return float(np.sort(a)[k-1]) if k <= len(a) else math.inf


def encode_quantile(q):
    return {'value': float(q) if math.isfinite(q) else None, 'infinite': not math.isfinite(q)}


def decode_quantile(q):
    return math.inf if q['infinite'] else q['value']


class ConformalCalibrator:
    def __init__(self, alphas=(.1, .05, .01), scope='sequence'):
        self.alphas, self.scope = list(alphas), scope

    def fit(self, records, metadata=None):
        scores = aggregate_scores(records, self.scope)
        self.artifact = {'scope': self.scope, 'scores': scores, 'n': len(scores),
                         'quantiles': {str(a): encode_quantile(conformal_quantile(scores.values(), a)) for a in self.alphas},
                         'metadata': metadata or {}, 'target': 'visible annotated coordinates of existence-filtered Hungarian-matched lanes'}
        return self

    def quantile(self, alpha):
        return decode_quantile(self.artifact['quantiles'][str(alpha)])

    def save(self, path):
        write_json(path, self.artifact)
