import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from common import load_config

torch.set_num_threads(2)


@pytest.fixture
def cfg():
    return load_config(Path(__file__).resolve().parents[1] / 'configs/smoke.yaml')


@pytest.fixture
def target():
    return {'points': torch.tensor([[[0., 3., -1.], [0., 28., -1.], [0., 53., -1.], [0., 78., -1.], [0., 103., -1.]]]),
            'valid': torch.ones(1, 5, dtype=torch.bool), 'visibility': torch.ones(1, 5), 'projection': None,
            'sequence': 'fixture_sequence', 'scene': 'fixture', 'frame_id': 'fixture/frame.jpg'}


def make_fixture_data(folder, cfg, train_count=3):
    """Explicit artificial software fixtures. Never used as research datasets."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(cfg)
    manifest_dir = folder / 'splits'; manifest_dir.mkdir()
    cfg['dataset']['manifests'] = str(manifest_dir)
    cfg['dataset']['augment'] = {}
    cfg['training']['output'] = str(folder / 'run')
    cfg['evaluation']['existence_threshold'] = 0.0
    for partition, count in [('train', train_count), ('validation', 1), ('calibration', 2), ('evaluation', 2)]:
        records = []
        for i in range(count):
            image = folder / f'FIXTURE_{partition}_{i}.png'
            Image.fromarray(np.full((64, 96, 3), 80+i, np.uint8)).save(image)
            record = dict(frame_id=f'{partition}_{i}/frame.png', sequence=f'FIXTURE_{partition}_{i}', scene='synthetic software fixture',
                          image=str(image), annotation_data={'lane_lines': [{'xyz': [[3, 28, 53, 78, 103], [0]*5, [-1]*5], 'visibility': [1]*5}],
                                                            'intrinsic': [[50, 0, 48], [0, 50, 32], [0, 0, 1]]})
            records.append(record)
        (manifest_dir / f'{partition}.json').write_text(json.dumps(records))
    return cfg
