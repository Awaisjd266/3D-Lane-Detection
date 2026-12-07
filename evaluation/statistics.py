"""Sequence-unit bootstrap and paired permutation tests; no frame iid claims."""
import numpy as np


def bootstrap_mean(sequence_values, repetitions=2000, seed=42):
    values = np.asarray(sequence_values, float)
    if not len(values): return {'mean': None, 'ci95': None, 'sequences': 0}
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(repetitions)])
    return {'mean': float(values.mean()), 'ci95': np.quantile(means, [.025, .975]).tolist(), 'sequences': len(values), 'bootstrap_repetitions': repetitions}


def paired_permutation(first, second, repetitions=10000, seed=42):
    """Two-sided paired sign-flip test; require aligned independent sequences."""
    if set(first) != set(second) or not first:
        raise ValueError('Paired tests require identical nonempty sequence IDs')
    delta = np.array([first[key] - second[key] for key in sorted(first)])
    rng = np.random.default_rng(seed)
    observed = abs(delta.mean())
    extreme = sum(abs((delta*rng.choice([-1, 1], len(delta))).mean()) >= observed for _ in range(repetitions))
    return {'mean_paired_difference': float(delta.mean()), 'p_two_sided': (extreme+1)/(repetitions+1), 'sequences': len(delta)}


def summarize_seeds(values):
    """Across-training-seed Student t interval, distinct from sequence bootstrap."""
    from scipy.stats import t
    values = np.asarray(values, float)
    if len(values) < 2: raise ValueError('At least two independent runs required')
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    half = float(t.ppf(.975, len(values)-1) * sd / np.sqrt(len(values)))
    return {'mean': mean, 'standard_deviation': sd, 'ci95': [mean-half, mean+half], 'seeds': len(values)}
