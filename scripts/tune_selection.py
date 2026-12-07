"""Select width threshold using validation only; save settings before calibration."""
import argparse
import copy
from pathlib import Path
import sys
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config, write_json
from inference.predict import load_model
from datasets import build_dataset
from evaluation.pipeline import collect


def tune(checkpoint, cfg, thresholds, max_risk_m):
    model, saved = load_model(checkpoint, cfg['training']['device'])
    cfg = copy.deepcopy(cfg); cfg['model'] = saved['config']['model']
    cfg['dataset']['resolution'] = saved['config']['dataset']['resolution']
    ds = build_dataset(cfg, 'validation')
    results = []
    for threshold in thresholds:
        cfg['evaluation']['existence_threshold'] = threshold
        records, counts = collect(model, ds, cfg)
        if not records: continue
        widths = np.array([2*np.log(20)*r['b'][r['valid']].max() for r in records])
        risks = np.array([r['risk'] for r in records])
        for width in np.unique(np.quantile(widths, np.linspace(.1, 1, 10))):
            mask = widths <= width
            results.append({'existence_threshold': threshold, 'max_width_m': float(width),
                            'validation_risk_m': float(risks[mask].mean()), 'accepted_lanes': int(mask.sum())})
    feasible = [r for r in results if r['validation_risk_m'] <= max_risk_m]
    if not feasible: raise ValueError('No validation candidate meets requested diagnostic risk bound')
    best = max(feasible, key=lambda r: r['accepted_lanes'])
    return best, results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint', required=True); p.add_argument('--config', required=True)
    p.add_argument('--max-risk-m', required=True, type=float); p.add_argument('--thresholds', nargs='+', type=float, default=[.3, .5, .7])
    p.add_argument('--output', default='outputs/selection.yaml')
    a = p.parse_args(); cfg = load_config(a.config); best, results = tune(a.checkpoint, cfg, a.thresholds, a.max_risk_m)
    cfg['evaluation'].update({k: best[k] for k in ['existence_threshold', 'max_width_m']})
    if Path(a.output).exists(): raise FileExistsError(a.output)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(yaml.safe_dump(cfg)); write_json(str(a.output)+'.audit.json', {'best': best, 'candidates': results, 'width_reference': 'uncalibrated Laplace 95%; fixed metre threshold before calibration; actual acceptance changes with q'})
