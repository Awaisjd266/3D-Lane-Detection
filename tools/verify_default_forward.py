"""One full configured-resolution CPU forward check, never model training."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from common import load_config, write_json
from models import LaneModel


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', default='outputs/default_forward.json')
    a = p.parse_args(); cfg = load_config('configs/openlane.yaml')
    cfg['model']['pretrained'] = False
    torch.set_num_threads(2); torch.manual_seed(42)
    model = LaneModel(cfg['model']).eval()
    image = torch.zeros(1, 3, *cfg['dataset']['resolution'])
    with torch.inference_mode(): out = model(image)
    assert all(torch.isfinite(t).all() for t in out.values())
    result = {'purpose': 'Default configuration software forward check only; untrained weights, artificial image, CPU',
              'image_shape': list(image.shape), 'output_shapes': {k: list(v.shape) for k, v in out.items()},
              'parameters': sum(p.numel() for p in model.parameters()), 'all_outputs_finite': True,
              'positive_scales': bool((out['b'] > 0).all()), 'training_performed': False}
    write_json(a.output, result); print(result)
