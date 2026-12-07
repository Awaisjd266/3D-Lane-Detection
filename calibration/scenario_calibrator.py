"""Sequence-level Mondrian groups with global fallback for small categories."""
from .conformal_calibrator import ConformalCalibrator


def fit_scenarios(records, alphas, min_sequences=30):
    global_fit = ConformalCalibrator(alphas).fit(records).artifact
    sequence_scenes = {}
    for r in records:
        sequence_scenes.setdefault(r['sequence'], set()).add(r['scene'])
    # A sequence with multiple frame tags belongs to a predeclared 'mixed' group.
    labels = {s: next(iter(tags)) if len(tags) == 1 else 'mixed' for s, tags in sequence_scenes.items()}
    groups = {}
    for scene in sorted(set(labels.values())):
        subset = [r for r in records if labels[r['sequence']] == scene]
        if len({r['sequence'] for r in subset}) >= min_sequences:
            groups[scene] = ConformalCalibrator(alphas).fit(subset).artifact
    return {'global': global_fit, 'groups': groups, 'sequence_scene_policy': 'uniform tag else mixed', 'minimum_sequences': min_sequences}
