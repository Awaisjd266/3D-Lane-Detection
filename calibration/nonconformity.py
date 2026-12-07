"""Visible annotated coordinates only; all matching choices frozen pre-calibration."""
import numpy as np


def normalized_residual(mu, b, gt, valid, epsilon=1e-8):
    mu, b, gt = map(np.asarray, (mu, b, gt))
    mask = np.asarray(valid, bool) & np.isfinite(gt).all(-1)
    if not np.isfinite(mu[mask]).all() or not np.isfinite(b[mask]).all() or (b[mask] <= 0).any():
        raise ValueError('Invalid predictions in nonconformity')
    # Exact b denominator gives intervals mu +/- q*b with no epsilon mismatch.
    # Scales <= epsilon are rejected rather than silently changing the statistic.
    if (b[mask] <= epsilon).any():
        raise ValueError('Scale below calibration epsilon; increase model minimum scale')
    return np.abs(gt[mask] - mu[mask]) / b[mask]


def aggregate_scores(records, scope='sequence'):
    """Records contain sequence, scene, and one lane's residual array (Nx3)."""
    grouped = {}
    if scope not in ('point', 'lane', 'sequence'):
        raise ValueError(scope)
    for i, record in enumerate(records):
        residual = np.asarray(record['residual'])
        if not residual.size:
            continue
        if scope == 'point':
            for j, value in enumerate(residual.max(-1)):
                grouped[f'{i}:{j}'] = float(value)
        elif scope == 'lane':
            grouped[str(i)] = float(residual.max())
        else:
            key = record['sequence']
            grouped[key] = max(grouped.get(key, 0), float(residual.max()))
    return grouped
