import numpy as np
import pytest
from evaluation.risk_coverage import risk_coverage
from evaluation.uncertainty_metrics import uncertainty_metrics
from evaluation.statistics import bootstrap_mean, paired_permutation, summarize_seeds
from evaluation.robustness import corruption
import torch


def test_risk_ties_and_geometry_metrics():
    curve = risk_coverage([1, 3, 2], [1, 1, 2])
    assert curve['coverage'] == [2/3, 1.]
    assert curve['risk_m'] == [2., 2.]
    assert curve['aurc_m'] == pytest.approx(2.)
    u = uncertainty_metrics(np.zeros((2, 3)), np.ones((2, 3)), np.ones((2, 3)), [1, 1], 2., .9)
    assert u['picp'] == 1 and u['mpiw_m'] == 4 and u['simultaneous']


def test_statistics_sequence_units():
    assert bootstrap_mean([1, 2, 3], seed=42) == bootstrap_mean([1, 2, 3], seed=42)
    assert summarize_seeds([1, 2, 3])['standard_deviation'] == 1
    with pytest.raises(ValueError): paired_permutation({'s1': 1}, {'s2': 2})
    assert paired_permutation({'s1': 1, 's2': 1}, {'s1': 1, 's2': 1}, repetitions=99)['p_two_sided'] == 1


@pytest.mark.parametrize('name', ['fog', 'night', 'brightness', 'blur', 'noise', 'compression', 'occlusion'])
def test_corruption_preserves_shapes_finite(name):
    image = torch.zeros(1, 3, 64, 96)
    out = corruption(name)(image)
    assert out.shape == image.shape and torch.isfinite(out).all()
