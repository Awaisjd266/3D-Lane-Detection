import numpy as np


def risk_coverage(risks, uncertainty):
    """Matched-lane geometric risk; coverage fraction of those matched lanes.

Misses and background are outside this conditional curve and reported separately.
Ties share a threshold and are evaluated together, avoiding arbitrary tie order.
"""
    risks, uncertainty = np.asarray(risks, float), np.asarray(uncertainty, float)
    if not len(risks):
        return {'coverage': [], 'risk_m': [], 'aurc_m': None}
    order = np.argsort(uncertainty, kind='stable')
    u, r = uncertainty[order], risks[order]
    ends = np.r_[np.flatnonzero(u[:-1] != u[1:]), len(r)-1]
    coverage = (ends+1) / len(r)
    risk = np.cumsum(r)[ends] / (ends+1)
    area = float(np.sum(risk * np.diff(np.r_[0., coverage])))
    return {'coverage': coverage.tolist(), 'risk_m': risk.tolist(), 'aurc_m': area}
