"""Evaluate fixed checkpoints under predeclared appearance corruptions."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config, write_json
from evaluate import run_evaluation
from evaluation.robustness import corruption


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--config', required=True); p.add_argument('--calibration')
    p.add_argument('--output', default='outputs/robustness'); p.add_argument('--severity', type=int, default=1)
    p.add_argument('--conditions', nargs='+', default=['fog', 'night', 'brightness', 'blur', 'noise', 'occlusion', 'compression'])
    a = p.parse_args(); cfg = load_config(a.config); reports = {}
    for name in a.conditions:
        reports[name] = run_evaluation(a.checkpoint, cfg, Path(a.output)/name, a.calibration, corruption=corruption(name, a.severity))
    write_json(Path(a.output)/'comparison.json', reports)


if __name__ == '__main__': main()
