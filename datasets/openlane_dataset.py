"""OpenLane v1.x xyz: camera axes forward/left/up, stored as 3xN."""
import numpy as np
from .dataset_utils import LaneDataset, transform_points, OPENLANE_TO_CANONICAL


class OpenLaneDataset(LaneDataset):
    def parse(self, record):
        data = self.annotation(record)
        lanes, masks = [], []
        for lane in data['lane_lines']:
            p = np.asarray(lane['xyz'], dtype=float)
            if p.ndim != 2 or p.shape[0] != 3:
                raise ValueError('OpenLane xyz must be 3xN')
            lanes.append(transform_points(p.T, OPENLANE_TO_CANONICAL))
            masks.append(np.asarray(lane['visibility']) > 0)
        K = np.asarray(data['intrinsic'], dtype=float) if 'intrinsic' in data else None
        return lanes, masks, K, {'raw_extrinsic': data.get('extrinsic'), 'raw_intrinsic': data.get('intrinsic')}
