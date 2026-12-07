"""Untouched-sequence diagnostics and official-format export; no invented scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import load_config, file_digest, write_json
from inference.predict import load_model
from evaluation.pipeline import dataset_for_checkpoint, collect
from evaluation.detection_metrics import detection_metrics
from evaluation.geometry_metrics import geometric_errors, chamfer_distance
from evaluation.uncertainty_metrics import uncertainty_metrics
from evaluation.risk_coverage import risk_coverage
from calibration.conformal_calibrator import decode_quantile
from evaluation.statistics import bootstrap_mean


def summarize(records, counts, cfg, calibration=None, alpha=.05):
    matched_tp = sum(r['risk'] <= cfg['evaluation']['match_distance_m'] for r in records)
    result = detection_metrics(matched_tp, counts['predicted']-matched_tp, counts['ground_truth']-matched_tp)
    result['matching_counts'] = counts
    result['official_metrics'] = {'status': 'not_run; invoke the separately installed official evaluator on exports'}
    if not records:
        result['geometry'] = None; result['uncertainty'] = None
        return result, []
    geometry = [geometric_errors(r['mu'], r['gt'], r['valid']) for r in records]
    result['geometry_lane_macro_average'] = {key: float(np.mean([r[key] for r in geometry])) for key in geometry[0]}
    result['custom_chamfer_m'] = float(np.mean([chamfer_distance(r['mu'][r['valid']], r['gt'][r['valid']]) for r in records]))
    per_sequence = {}
    for r in records:
        per_sequence.setdefault(r['sequence'], []).append(r['risk'])
    seq_risk = [np.mean(v) for v in per_sequence.values()]
    result['sequence_mean_risk_bootstrap'] = bootstrap_mean(seq_risk)
    table = []
    if records[0]['b'] is not None:
        result['nll_metres_lane_macro'] = float(np.mean([uncertainty_metrics(r['mu'], r['b'], r['gt'], r['valid'], 1., .5)['nll_per_coordinate_metres'] for r in records]))
        uncertainty = []
        for r in records:
            visible = r.get('predicted_visible', r['valid'])
            factor = 2*r['quantile'] if calibration and r.get('quantile') is not None else 2.
            uncertainty.append(float((factor*r['b'][visible]).max()) if visible.any() else float('inf'))
        result['risk_coverage'] = risk_coverage([r['risk'] for r in records], uncertainty)
    if calibration:
        q = decode_quantile(calibration['quantiles'][str(alpha)])
        groups = calibration.get('scenarios', {}).get('groups', {})
        tags = {}
        for r in records: tags.setdefault(r['sequence'], set()).add(r['scene'])
        seq_coverage, covered, coordinates = {}, 0, 0
        widths, accepted, accepted_risks = [], 0, []
        for r in records:
            scene = next(iter(tags[r['sequence']])) if len(tags[r['sequence']]) == 1 else 'mixed'
            local_q = r.get('quantile')
            if local_q is None: local_q = decode_quantile(groups[scene]['quantiles'][str(alpha)]) if scene in groups else q
            u = uncertainty_metrics(r['mu'], r['b'], r['gt'], r['valid'], local_q, 1-alpha)
            covered += u['covered_coordinates']; coordinates += u['coordinates']
            seq_coverage[r['sequence']] = seq_coverage.get(r['sequence'], True) and u['simultaneous']
            widths.append(u['mpiw_m'])
            predicted_visible = r.get('predicted_visible', r['valid'])
            max_width = float((2*local_q*r['b'][predicted_visible]).max()) if predicted_visible.any() else float('inf')
            accept = r.get('accepted')
            if accept is None: accept = bool(np.isfinite(max_width) and max_width <= cfg['evaluation']['max_width_m'])
            accepted += accept
            if accept: accepted_risks.append(r['risk'])
            table.append(dict(sequence=r['sequence'], frame_id=r['frame_id'], query=r['query'], risk_m=r['risk'], picp=u['picp'], mpiw_m=u['mpiw_m'], accepted=accept))
        result['uncertainty'] = dict(alpha=alpha, scope=calibration['scope'], picp=covered/coordinates,
                    lane_macro_mpiw_m=None if any(v is None for v in widths) else float(np.mean(widths)),
                    sequence_simultaneous_coverage=float(np.mean(list(seq_coverage.values()))), eligible_sequences=len(seq_coverage),
                    absolute_sequence_calibration_error=abs(np.mean(list(seq_coverage.values()))-(1-alpha)))
        result['selection_matched_geometry_diagnostic'] = dict(accepted_fraction=accepted/len(records), risk_m=float(np.mean(accepted_risks)) if accepted_risks else None,
                                                           mask='Acceptance uses predicted visibility, identical to deployment; geometric risk uses GT-visible points')
    if not table:
        table = [dict(sequence=r['sequence'], frame_id=r['frame_id'], query=r['query'], risk_m=r['risk']) for r in records]
    return result, table


def run_evaluation(checkpoint, config, output, calibration_path=None, alpha=.05, corruption=None):
    model, saved = load_model(checkpoint, config['training']['device'])
    dataset, cfg = dataset_for_checkpoint(config, saved, 'evaluation')
    calibration = None
    if calibration_path:
        calibration = json.loads(Path(calibration_path).read_text())
        if calibration['metadata']['checkpoint_sha256'] != file_digest(checkpoint):
            raise ValueError('Calibration belongs to another checkpoint')
        if calibration['metadata']['evaluation'] != cfg['evaluation'] or calibration['metadata']['matching'] != cfg['matching']:
            raise ValueError('Frozen matching/selection settings differ from calibration')
        eval_ids = {r['sequence'] for r in dataset.records}
        if eval_ids & set(calibration['metadata']['calibration_sequences']):
            raise ValueError('Evaluation/calibration sequence overlap')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    records, counts = collect(model, dataset, cfg, output, corruption, calibration, alpha)
    report, table = summarize(records, counts, cfg, calibration, alpha)
    report['dataset'] = cfg['dataset']['name']
    report['total_evaluation_sequences'] = len({r['sequence'] for r in dataset.records})
    report['empty_match_sequences_excluded_from_geometry'] = sorted({r['sequence'] for r in dataset.records} - {r['sequence'] for r in records})
    report['domain_shift'] = bool(calibration and calibration['metadata']['dataset'] != cfg['dataset']['name'])
    write_json(output / 'metrics.json', report)
    if table:
        with (output / 'lanes.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--config', required=True)
    p.add_argument('--output', default='outputs/evaluation'); p.add_argument('--calibration')
    p.add_argument('--alpha', type=float, default=.05)
    p.add_argument('--official-cwd', help='Working directory of separately installed official kit')
    p.add_argument('--official-command', nargs=argparse.REMAINDER, help='Tokenized official evaluator command, after all other arguments')
    args = p.parse_args()
    print(json.dumps(run_evaluation(args.checkpoint, load_config(args.config), args.output, args.calibration, args.alpha), indent=2))
    if args.official_command:
        from evaluation.benchmark_evaluation import run_official
        text = run_official(args.official_command, args.official_cwd)
        (Path(args.output)/'official_evaluator_output.txt').write_text(text, encoding='utf8')
        print(text)


if __name__ == '__main__': main()
