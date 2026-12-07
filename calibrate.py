"""Fit on independent calibration sequences only, after checkpoint selection."""
import argparse
import time
from pathlib import Path
from common import load_config, digest, file_digest, write_json
from inference.predict import load_model
from evaluation.pipeline import dataset_for_checkpoint, collect
from calibration.conformal_calibrator import ConformalCalibrator
from calibration.scenario_calibrator import fit_scenarios
from datasets.split_sequences import assert_disjoint


def run_calibration(checkpoint, config, output, alphas=None, scope=None, scenarios=False):
    model, saved = load_model(checkpoint, config['training']['device'])
    folder = Path(config['dataset']['manifests'])
    assert_disjoint([folder / f'{part}.json' for part in ('train', 'validation', 'calibration', 'evaluation')])
    if saved['config']['model']['kind'] != 'probabilistic':
        raise ValueError('Calibration requires a probabilistic checkpoint')
    dataset, cfg = dataset_for_checkpoint(config, saved, 'calibration')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    records, counts = collect(model, dataset, cfg)
    metadata = dict(checkpoint_sha256=file_digest(checkpoint), manifest_sha256=digest(dataset.records),
                    calibration_sequences=sorted({r['sequence'] for r in dataset.records}),
                    eligible_sequences=sorted({r['sequence'] for r in records}),
                    ineligible_sequences=sorted({r['sequence'] for r in dataset.records} - {r['sequence'] for r in records}),
                    matching=cfg['matching'], evaluation=cfg['evaluation'], counts=counts,
                    seconds=time.perf_counter()-start, dataset=cfg['dataset']['name'],
                    preprocessing_resolution=cfg['dataset']['resolution'])
    fit = ConformalCalibrator(alphas or cfg['calibration']['alphas'], scope or cfg['calibration']['scope']).fit(records, metadata)
    if scenarios:
        if fit.scope != 'sequence':
            raise ValueError('Scenario groups implemented only for sequence scope')
        fit.artifact['scenarios'] = fit_scenarios(records, fit.alphas, cfg['calibration']['min_scenario_sequences'])
    fit.save(output)
    return fit.artifact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--config', required=True)
    p.add_argument('--output', default='outputs/calibration.json')
    p.add_argument('--alpha', nargs='+', type=float)
    p.add_argument('--scope', choices=['point', 'lane', 'sequence'])
    p.add_argument('--scenarios', action='store_true')
    args = p.parse_args()
    print(run_calibration(args.checkpoint, load_config(args.config), args.output, args.alpha, args.scope, args.scenarios))


if __name__ == '__main__': main()
