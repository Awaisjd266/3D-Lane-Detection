"""Established ApolloSim JSONL laneLines/Visibility and camera height/pitch."""
import numpy as np
from .dataset_utils import LaneDataset, transform_points


def ground_to_canonical(height, pitch):
    """Apollo ground x right/y forward/z up to camera-aligned right/forward/up."""
    c, s = np.cos(pitch), np.sin(pitch)
    out = np.eye(4)
    out[:3, :3] = [[1, 0, 0], [0, c, -s], [0, s, c]]
    # Benchmark projection_g2im uses camera translation [0,height,0]
    # after rotation, rather than rotating a ground-frame translation vector.
    out[:3, 3] = [0, 0, -height]
    return out


class ApolloDataset(LaneDataset):
    def parse(self, record):
        data = self.annotation(record)
        transform = ground_to_canonical(data['cam_height'], data['cam_pitch'])
        lanes = [transform_points(np.asarray(p), transform) for p in data['laneLines']]
        masks = [np.asarray(v) > 0 for v in data['laneLines_visibility']]
        K = data.get('intrinsic', self.cfg.get('intrinsic'))
        return lanes, masks, None if K is None else np.asarray(K, float), {'canonical_to_ground': np.linalg.inv(transform).tolist()}
