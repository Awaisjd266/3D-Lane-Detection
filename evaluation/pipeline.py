"""Shared frozen inference/matching pipeline for calibration and evaluation."""
import copy
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import build_dataset, collate
from losses.matching import match_lanes
from calibration.nonconformity import normalized_residual
from common import digest


def dataset_for_checkpoint(config, saved, partition):
    cfg = copy.deepcopy(config)
    # Architecture, target sampling and image preprocessing are checkpoint-bound.
    cfg['model'] = saved['config']['model']
    cfg['dataset']['resolution'] = saved['config']['dataset']['resolution']
    dataset = build_dataset(cfg, partition)
    seq = {r['sequence'] for r in dataset.records}
    used = set().union(*[set(v) for v in saved.get('partition_ids', {}).values()])
    if seq & used:
        raise ValueError(f'{partition} overlaps checkpoint training/selection sequences')
    return dataset, cfg


@torch.inference_mode()
def collect(model, dataset, cfg, export_dir=None, corruption=None, calibration=None, alpha=.05):
    """Existence-filtered matching; no geometric gate on uncertainty population."""
    records, frames = [], []
    counts = dict(predicted=0, ground_truth=0, unmatched_gt=0, unmatched_pred=0)
    counts.update(selective_accepted_queries=0, selective_uncertain_queries=0, rejected_background_queries=0)
    device = next(model.parameters()).device
    tags = {}
    for record in dataset.records: tags.setdefault(record['sequence'], set()).add(record.get('scene', 'unknown'))
    for images, targets in DataLoader(dataset, batch_size=1, collate_fn=collate):
        if corruption:
            images = corruption(images)
        out = model(images.to(device))
        p = {k: v[0] for k, v in out.items()}
        target = targets[0]
        scene_tags = tags[target['sequence']]
        sequence_scene = next(iter(scene_tags)) if len(scene_tags) == 1 else 'mixed'
        selection = None
        local_q = None
        if calibration:
            from calibration.conformal_calibrator import decode_quantile
            from inference.selective_prediction import selective_prediction
            group = calibration.get('scenarios', {}).get('groups', {}).get(sequence_scene, calibration)
            local_q = decode_quantile(group['quantiles'][str(alpha)])
            selection = selective_prediction(p, local_q, cfg['evaluation']['existence_threshold'], cfg['evaluation']['max_width_m'], cfg['evaluation']['visibility_threshold'])
            for name, key in [('accepted', 'selective_accepted_queries'), ('uncertain', 'selective_uncertain_queries'), ('background', 'rejected_background_queries')]:
                counts[key] += int(selection[name].sum())
        ids = (p['existence'] >= cfg['evaluation']['existence_threshold']).nonzero().flatten()
        rows, cols = match_lanes(p, target, model.coordinate_scale, model.coordinate_offset, cfg['matching'], candidates=ids)
        counts['predicted'] += len(ids); counts['ground_truth'] += len(target['points'])
        counts['unmatched_gt'] += len(target['points']) - len(cols)
        counts['unmatched_pred'] += len(ids) - len(rows)
        for row, col in zip(rows.tolist(), cols.tolist()):
            valid = target['valid'][col].numpy()
            gt, mu = target['points'][col].numpy(), p['mu'][row].cpu().numpy()
            b = p['b'][row].cpu().numpy() if 'b' in p else None
            residual = normalized_residual(mu, b, gt, valid, cfg['calibration']['epsilon']) if b is not None else None
            records.append(dict(sequence=target['sequence'], scene=sequence_scene, frame_scene=target['scene'], frame_id=target['frame_id'], query=row,
                                mu=mu, b=b, gt=gt, valid=valid, residual=residual,
                                quantile=local_q, accepted=bool(selection['accepted'][row]) if selection else None,
                                predicted_visible=p['visibility'][row].cpu().numpy() >= cfg['evaluation']['visibility_threshold'],
                                risk=float(np.linalg.norm(mu[valid] - gt[valid], axis=-1).mean())))
        if export_dir is not None:
            from inference.export_predictions import export_prediction, benchmark_record
            from common import write_json
            safe_id = Path(target['frame_id'])
            if safe_id.is_absolute() or '..' in safe_id.parts:
                raise ValueError('frame_id must be a safe relative path')
            export_prediction(Path(export_dir) / 'canonical' / safe_id.with_suffix('.json'), p, selection, metadata={'frame_id': target['frame_id'], 'sequence': target['sequence']})
            frames.append(benchmark_record(p, cfg['dataset']['name'], target, cfg['evaluation']['existence_threshold'], cfg['evaluation']['visibility_threshold']))
            if cfg['dataset']['name'] in ('once', 'openlane'):
                write_json(Path(export_dir) / 'official' / safe_id.with_suffix('.json'), frames[-1])
    if export_dir is not None and cfg['dataset']['name'] == 'apollo':
        path = Path(export_dir) / 'official_predictions.jsonl'
        import json
        path.write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in frames), encoding='utf8')
    if export_dir is not None:
        (Path(export_dir)/'test_list.txt').write_text(''.join(r['frame_id']+'\n' for r in dataset.records), encoding='utf8')
    return records, counts
