import json
import math
import numpy as np
import torch
from inference.export_predictions import export_prediction, benchmark_record
from inference.selective_prediction import selective_prediction


def test_unbounded_archive_and_official_axes(tmp_path):
    p = dict(mu=torch.tensor([[[1., 10., -2.], [2., 20., -2.]]]), b=torch.ones(1, 2, 3), existence=torch.ones(1), visibility=torch.ones(1, 2))
    path = tmp_path/'prediction.json'
    export_prediction(path, p, selective_prediction(p, math.inf))
    value = json.loads(path.read_text())
    assert value['reliability']['unbounded'] and value['reliability']['upper'][0][0][0] is None
    once = benchmark_record(p, 'once', {'frame_id': 'x'})
    assert once['lanes'][0]['points'] == [[1., 2., 10.], [2., 2., 20.]]
    openlane = benchmark_record(p, 'openlane', {'frame_id': 'x', 'raw_intrinsic': np.eye(3).tolist(), 'raw_extrinsic': np.eye(4).tolist()})
    assert openlane['lane_lines'][0]['xyz'] == [[10., 20.], [-1., -2.], [-2., -2.]]
