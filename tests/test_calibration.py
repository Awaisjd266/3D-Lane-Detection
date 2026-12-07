import math
import numpy as np
import pytest
import torch
from calibration.conformal_calibrator import *
from calibration.nonconformity import *
from calibration.prediction_intervals import prediction_intervals
from calibration.scenario_calibrator import fit_scenarios
from inference.selective_prediction import selective_prediction


def test_quantile_finite_and_infinite():
    assert conformal_quantile(range(1, 20), .1) == 18
    assert math.isinf(conformal_quantile([1, 2], .05))
    with pytest.raises(ValueError): conformal_quantile([], .1)
    with pytest.raises(ValueError): conformal_quantile([np.nan], .1)


def test_sequence_maximum_and_groups():
    records = [{'sequence': 'a', 'scene': 'night', 'residual': [[1, 2, 3]]},
               {'sequence': 'a', 'scene': 'night', 'residual': [[9, 1, 1]]},
               {'sequence': 'b', 'scene': 'day', 'residual': [[1, 1, 1]]}]
    assert aggregate_scores(records) == {'a': 9., 'b': 1.}
    fit = ConformalCalibrator([.5]).fit(records)
    assert fit.artifact['n'] == 2 and fit.quantile(.5) == 9
    groups = fit_scenarios(records, [.5], min_sequences=2)
    assert not groups['groups']


def test_intervals_and_selective_no_visible():
    mu = torch.zeros(2, 3, 3); b = torch.ones_like(mu)
    lower, upper = prediction_intervals(mu, b, 2.)
    assert torch.equal(upper-lower, torch.full_like(mu, 4))
    pred = dict(mu=mu, b=b, existence=torch.ones(2), visibility=torch.tensor([[1., 1., 1.], [0., 0., 0.]]))
    selected = selective_prediction(pred, 2., max_width_m=5)
    assert selected['accepted'].tolist() == [True, False]
    selected = selective_prediction(pred, math.inf)
    assert not selected['accepted'].any()


def test_residual_matches_interval_exactly():
    mu, gt, b = np.zeros((2, 3)), np.ones((2, 3)), np.full((2, 3), .5)
    residual = normalized_residual(mu, b, gt, [1, 1])
    assert (residual == 2).all()
    lower, upper = prediction_intervals(torch.tensor(mu), torch.tensor(b), 2.)
    assert (torch.tensor(gt) <= upper).all()


def test_synthetic_exchangeable_coverage():
    # Deterministic Monte Carlo software check, not a real-data experiment.
    rng = np.random.default_rng(42)
    scores = rng.exponential(size=9999)
    q = conformal_quantile(scores, .1)
    future = rng.exponential(size=100000)
    assert .88 < np.mean(future <= q) < .92
