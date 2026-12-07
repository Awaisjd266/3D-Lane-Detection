import numpy as np
from scipy.spatial.distance import cdist


def geometric_errors(mu, gt, valid):
    mask = np.asarray(valid, bool) & np.isfinite(gt).all(-1)
    if not mask.any():
        return {}
    delta = np.asarray(mu)[mask] - np.asarray(gt)[mask]
    return {'lateral_mae_m': float(np.abs(delta[:, 0]).mean()), 'longitudinal_mae_m': float(np.abs(delta[:, 1]).mean()),
            'vertical_mae_m': float(np.abs(delta[:, 2]).mean()), 'point_error_m': float(np.linalg.norm(delta, axis=-1).mean())}


def chamfer_distance(first, second):
    """Symmetric mean nearest-neighbour Euclidean distance (custom, unsquared)."""
    if not len(first) or not len(second):
        raise ValueError('Chamfer distance requires two nonempty point sets')
    d = cdist(first, second)
    return float((d.min(0).mean() + d.min(1).mean()) / 2)
