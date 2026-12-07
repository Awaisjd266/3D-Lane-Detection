"""Persistent tiny CPU verification, clearly marked synthetic software-only."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from common import load_config, write_json
from tests.conftest import make_fixture_data
from training.trainer import fit
from calibrate import run_calibration
from evaluate import run_evaluation
from infer import run_inference
from evaluation.efficiency import measure
from inference.predict import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', default='outputs/SOFTWARE_SMOKE')
    a = p.parse_args(); root = Path(a.output)
    if root.exists(): raise FileExistsError(root)
    torch.set_num_threads(2)
    start = time.perf_counter()
    cfg = make_fixture_data(root, load_config('configs/smoke.yaml'))
    checkpoint = fit(cfg)
    run_calibration(checkpoint, cfg, root/'calibration.json', [.5, .1, .05, .01])
    report = run_evaluation(checkpoint, cfg, root/'evaluation', root/'calibration.json', .5)
    run_inference(next(root.glob('FIXTURE_evaluation*.png')), checkpoint, root/'single_image.json', root/'calibration.json', .5, 'cpu')
    model, _ = load_model(checkpoint, 'cpu')
    efficiency = measure(model, cfg['dataset']['resolution'], warmup=1, repetitions=3)
    write_json(root/'efficiency.json', efficiency)
    result = {'purpose': 'SYNTHETIC SOFTWARE VERIFICATION ONLY; NO RESEARCH PERFORMANCE CLAIMS',
              'training': 'one epoch, 3 fixtures, 2 optimizer updates including incomplete accumulation group',
              'validation': 'passed', 'calibration': 'passed; tiny-n unbounded intervals retained',
              'single_image_inference': 'passed', 'evaluation': 'passed', 'seconds': time.perf_counter()-start,
              'device': 'CPU', 'resolution': [64, 96], 'full_dataset_training': False}
    write_json(root/'verification.json', result); print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
