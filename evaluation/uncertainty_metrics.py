import numpy as np


def uncertainty_metrics(mu, b, gt, valid, q, nominal):
    """Coordinate PICP/MPIW, simultaneous coordinate coverage and physical NLL."""
    mask = np.asarray(valid, bool) & np.isfinite(gt).all(-1)
    residual = np.abs(np.asarray(mu)[mask] - np.asarray(gt)[mask])
    scale = np.asarray(b)[mask]
    if not residual.size:
        return {}
    covered = residual <= q * scale
    width = float((2*q*scale).mean())
    picp = float(covered.mean())
    return {'nll_per_coordinate_metres': float((residual/scale + np.log(2*scale)).mean()),
            'picp': picp, 'mpiw_m': width if np.isfinite(width) else None,
            'unbounded': not np.isfinite(width), 'absolute_marginal_calibration_error': abs(picp-nominal),
            'simultaneous': bool(covered.all()), 'covered_coordinates': int(covered.sum()), 'coordinates': covered.size}
