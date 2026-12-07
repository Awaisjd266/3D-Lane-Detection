"""Validation-frozen existence and maximum interval-width selection."""
import torch
from calibration.prediction_intervals import prediction_intervals


def selective_prediction(prediction, q, existence_threshold=.5, max_width_m=3., visibility_threshold=.5):
    lower, upper = prediction_intervals(prediction['mu'], prediction['b'], q)
    widths = upper-lower
    visible = prediction['visibility'] >= visibility_threshold
    lane_width = widths.masked_fill(~visible[..., None], 0).amax((-1, -2))
    has_points = visible.any(-1)
    foreground = prediction['existence'] >= existence_threshold
    accepted = foreground & has_points & torch.isfinite(lane_width) & (lane_width <= max_width_m)
    return {'accepted': accepted, 'uncertain': foreground & ~accepted, 'background': ~foreground,
            'lower': lower, 'upper': upper, 'max_visible_width_m': lane_width,
            'has_visible_points': has_points, 'quantile': q}
