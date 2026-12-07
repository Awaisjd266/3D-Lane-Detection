"""Canonical archive plus lossless coordinate conversion for external evaluators."""
import math
import numpy as np
import torch
from common import write_json
from datasets.dataset_utils import CANONICAL_TO_CAMERA, OPENLANE_TO_CANONICAL, transform_points


def json_array(tensor):
    a = tensor.detach().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)
    return np.where(np.isfinite(a), a, None).tolist()


def export_prediction(path, prediction, selection=None, metadata=None):
    result = {k: json_array(prediction[k]) for k in ('mu', 'existence', 'visibility')}
    if 'b' in prediction:
        result['b'] = json_array(prediction['b'])
    if selection is not None:
        result['reliability'] = {k: json_array(v) if isinstance(v, torch.Tensor) else v for k, v in selection.items() if k != 'quantile'}
        result['reliability']['quantile'] = None if not math.isfinite(selection['quantile']) else selection['quantile']
        result['reliability']['unbounded'] = not math.isfinite(selection['quantile'])
    result['metadata'] = metadata or {}
    result['coordinate_frame'] = 'camera origin; x right, y forward, z up; metres'
    write_json(path, result)


def benchmark_record(prediction, dataset, target, threshold=.5, visibility_threshold=.5):
    lanes, scores = [], []
    for p, score, vis in zip(prediction['mu'], prediction['existence'], prediction['visibility']):
        points = p.detach().cpu().numpy()[vis.detach().cpu().numpy() >= visibility_threshold]
        if score < threshold or len(points) < 2:
            continue
        if dataset == 'once':
            points = transform_points(points, CANONICAL_TO_CAMERA)
        elif dataset == 'openlane':
            points = transform_points(points, OPENLANE_TO_CANONICAL.T)
        elif dataset == 'apollo':
            points = transform_points(points, target['canonical_to_ground'])
        # Benchmark interpolation expects monotone longitudinal support.
        forward = 2 if dataset == 'once' else 0 if dataset == 'openlane' else 1
        points = points[np.argsort(points[:, forward], kind='stable')]
        lanes.append(points.tolist()); scores.append(float(score))
    if dataset == 'once':
        return {'lanes': [{'points': p, 'score': s} for p, s in zip(lanes, scores)]}
    if dataset == 'openlane':
        # Official OpenLane kit consumes per-frame lane_lines/xyz in raw axes.
        # Existence-only model: category=1 is a declared placeholder. Category
        # accuracy is not a meaningful result for this implementation.
        return {'file_path': target['frame_id'], 'intrinsic': target.get('raw_intrinsic'),
                'extrinsic': target.get('raw_extrinsic'),
                'lane_lines': [{'xyz': np.asarray(p).T.tolist(), 'category': 1, 'score': s} for p, s in zip(lanes, scores)]}
    return {'raw_file': target['frame_id'], 'laneLines': lanes, 'laneLines_prob': scores}
