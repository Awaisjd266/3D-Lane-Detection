"""Optional 2D-only lane-mask supervision; never exposed as 3D coordinates."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
from .dataset_utils import image_tensor, letterbox


def read_2d_records(root, annotations, format):
    root, annotations = Path(root), Path(annotations)
    records = []
    if format == 'culane':
        for line in annotations.read_text().splitlines():
            if not line.strip(): continue
            rel = line.split()[0].lstrip('/')
            label = (root/rel).with_suffix('.lines.txt')
            lanes = []
            for text in label.read_text().splitlines():
                numbers = list(map(float, text.split()))
                if len(numbers) % 2: raise ValueError(f'Uneven xy list: {label}')
                lanes.append(np.array(numbers).reshape(-1, 2).tolist())
            records.append({'image': str(root/rel), 'lanes': lanes})
    elif format == 'tusimple':
        for line in annotations.read_text().splitlines():
            if not line.strip(): continue
            data = json.loads(line)
            lanes = [[[x, y] for x, y in zip(lane, data['h_samples']) if x >= 0] for lane in data['lanes']]
            records.append({'image': str(root/data['raw_file']), 'lanes': lanes})
    elif format == 'bdd100k':
        for data in json.loads(annotations.read_text()):
            lanes = []
            for label in data.get('labels', []):
                if label['category'] not in ('lane', 'lane/road curb', 'lane/single white', 'lane/single yellow', 'lane/double white', 'lane/double yellow'):
                    continue
                for poly in label.get('poly2d', []):
                    # Cubic Bezier annotations need explicit tessellation; fail
                    # rather than interpreting control vertices as straight lines.
                    types = poly.get('types', 'L'*len(poly['vertices']))
                    if any(t not in ('L', 'M') for t in types):
                        raise ValueError('BDD100K curved poly2d requires official tessellation before mask pretraining')
                    lanes.append(poly['vertices'])
            records.append({'image': str(root/data['name']), 'lanes': lanes})
    else:
        raise ValueError('Choose verified schema: culane, tusimple, bdd100k; FoggyLane must declare its exported schema')
    return records


class Lane2DDataset(Dataset):
    def __init__(self, root, annotations, format, resolution=(720, 960), line_width=5):
        self.records = read_2d_records(root, annotations, format)
        self.resolution, self.line_width = resolution, line_width

    def __len__(self): return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record['image']) as src: image = src.convert('RGB')
        resized, _, affine = letterbox(image, self.resolution)
        mask = Image.new('L', resized.size); draw = ImageDraw.Draw(mask)
        for lane in record['lanes']:
            if len(lane) < 2: continue
            p = np.array(lane); p = p @ affine[:2, :2].T + affine[:2, 2]
            draw.line([tuple(x) for x in p], fill=255, width=self.line_width)
        return image_tensor(resized), torch.from_numpy(np.array(mask).copy()).float()[None]/255
