import json
from PIL import Image
from datasets.pretraining_2d import Lane2DDataset


def test_culane_tusimple_and_bdd_formats(tmp_path):
    Image.new('RGB', (100, 60)).save(tmp_path/'image.jpg')
    (tmp_path/'image.lines.txt').write_text('20 10 30 40\n')
    (tmp_path/'list.txt').write_text('/image.jpg\n')
    (tmp_path/'tusimple.json').write_text(json.dumps({'raw_file': 'image.jpg', 'lanes': [[20, 30]], 'h_samples': [10, 40]})+'\n')
    (tmp_path/'bdd.json').write_text(json.dumps([{'name': 'image.jpg', 'labels': [{'category': 'lane', 'poly2d': [{'vertices': [[20, 10], [30, 40]], 'types': 'LL'}]}]}]))
    for format, file in [('culane', 'list.txt'), ('tusimple', 'tusimple.json'), ('bdd100k', 'bdd.json')]:
        image, mask = Lane2DDataset(tmp_path, tmp_path/file, format, [60, 100])[0]
        assert image.shape == (3, 60, 100) and mask.sum() > 0
