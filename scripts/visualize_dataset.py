"""Inspect original RGB beside resized projections and sampled GT geometry."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from common import load_config
from datasets import build_dataset
from datasets.dataset_utils import letterbox
from visualization.plots import lanes_2d, lanes_3d


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', required=True)
    p.add_argument('--partition', default='validation'); p.add_argument('--index', type=int, default=0)
    p.add_argument('--prediction'); p.add_argument('--output', default='outputs/data_inspection')
    a = p.parse_args(); cfg = load_config(a.config); dataset = build_dataset(cfg, a.partition); dataset.augment = False
    _, t = dataset[a.index]; root = Path(a.output); root.mkdir(parents=True, exist_ok=True)
    with Image.open(t['image']) as source:
        original = source.convert('RGB'); original.save(root/'original_rgb.png')
        resized, _, _ = letterbox(original, cfg['dataset']['resolution'])
    gt = {'points': t['points'].numpy(), 'valid': t['valid'].numpy()}
    pred = json.loads(Path(a.prediction).read_text()) if a.prediction else {'mu': gt['points'], 'existence': np.ones(len(gt['points'])), 'visibility': gt['valid']}
    lanes_3d(pred, root/'geometry', gt)
    if t['projection'] is not None: lanes_2d(resized, pred, t['projection'].numpy(), root/'projections', gt)
