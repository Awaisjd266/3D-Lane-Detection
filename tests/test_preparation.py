import copy
import json
from pathlib import Path
from PIL import Image
from scripts.prepare_dataset import prepare


def test_index_real_file_layout_and_count_pairs(tmp_path, cfg):
    cfg = copy.deepcopy(cfg)
    cfg['dataset'].update(image_root=str(tmp_path/'images'), annotation_root=str(tmp_path/'labels'), manifests=str(tmp_path/'splits'))
    for partition, sequences in [('training', range(4)), ('validation', range(4, 5))]:
        for i in sequences:
            relative = Path(partition)/f'segment-{i}'/'frame.jpg'
            image = tmp_path/'images'/relative; image.parent.mkdir(parents=True); Image.new('RGB', (96, 64)).save(image)
            label = (tmp_path/'labels'/relative).with_suffix('.json'); label.parent.mkdir(parents=True)
            label.write_text(json.dumps({'file_path': relative.as_posix(), 'lane_lines': [{'xyz': [[3, 103], [0, 0], [-1, -1]], 'visibility': [1, 1]}], 'intrinsic': [[50, 0, 48], [0, 50, 32], [0, 0, 1]]}))
    result = prepare(cfg)
    assert result['missing_image_pairs'] == 0
    assert sum(r['images'] for r in result['partitions'].values()) == 5
    assert result['partitions']['evaluation']['sequences'] == 1
