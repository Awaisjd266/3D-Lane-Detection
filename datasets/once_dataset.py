"""ONCE labels use standard camera xyz (right/down/forward) as Nx3.

The published dataset page has an inconsistent prose axis description; its
numerical examples, projection calibration and benchmark use z as depth.
"""
import numpy as np
from .dataset_utils import LaneDataset, CANONICAL_TO_CAMERA, transform_points


class ONCEDataset(LaneDataset):
    def parse(self, record):
        data = self.annotation(record)
        lanes = [transform_points(np.asarray(p), CANONICAL_TO_CAMERA.T) for p in data['lanes']]
        masks = [np.ones(len(p), bool) for p in lanes]
        K = np.asarray(data['calibration'], dtype=float)[:, :3] if 'calibration' in data else None
        return lanes, masks, K, {'visibility_source': 'all annotated points; no per-point occlusion labels'}
