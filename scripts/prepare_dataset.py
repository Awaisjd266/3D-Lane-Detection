"""Index actual labeled RGB pairs and save auditable sequence partitions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config, write_json
from datasets import build_dataset
from datasets.split_sequences import split_sequences, save_splits


def index_partition(config, split, list_path=None):
    cfg = config['dataset']
    root = Path(cfg['annotation_root']).resolve()
    images = Path(cfg['image_root']).resolve()
    source = root / split
    mapping = json.loads(Path(cfg['sequence_map']).read_text()) if cfg.get('sequence_map') else {}
    if not source.exists():
        raise FileNotFoundError(f'Missing annotation source: {source}; see docs/DATASET_GUIDE.md')
    allowed = None
    if list_path:
        allowed = {str(Path(s.strip().lstrip('/')).with_suffix('')).replace('\\', '/') for s in Path(list_path).read_text().splitlines() if s.strip()}
    items = []
    if cfg['name'] == 'apollo':
        for line, text in enumerate(source.read_text().splitlines(), 1):
            if text.strip():
                items.append((source, json.loads(text), line))
    else:
        for p in sorted(source.rglob('*.json')):
            if p.stat().st_size:
                items.append((p, json.loads(p.read_text()), None))
    records, missing, seen = [], [], set()
    for path, data, line in items:
        if cfg['name'] == 'openlane':
            frame = data['file_path'].replace('\\', '/')
            sequence = mapping.get(frame, Path(frame).parent.name)
        elif cfg['name'] == 'once':
            rel = path.relative_to(source).with_suffix('.jpg')
            frame = rel.as_posix()
            sequence = rel.parts[0]
        else:
            frame = data['raw_file']
            if frame not in mapping:
                raise ValueError(f'ApolloSim sequence_map must identify the independent simulation run for {frame}; frame-wise splitting is forbidden')
            sequence = mapping[frame]
        key = str(Path(frame).with_suffix('')).replace('\\', '/')
        if allowed is not None and key not in allowed and f'{split}/{key}' not in allowed:
            continue
        image = images / frame
        if not image.is_file():
            missing.append(str(image)); continue
        if key in seen:
            raise ValueError(f'Duplicate image annotation: {frame}')
        seen.add(key)
        scene = data.get('scene', data.get('scene_tag', 'unknown'))
        if not isinstance(scene, str):
            scene = json.dumps(scene, sort_keys=True)
        record = dict(image=str(image), annotation=str(path), frame_id=frame, sequence=str(sequence), scene=scene)
        if line is not None:
            record['annotation_data'] = data
            record['annotation_line'] = line
        records.append(record)
    if not records:
        raise ValueError(f'No annotation/image pairs found for {source}')
    return records, missing


def prepare(config):
    cfg = config['dataset']
    train, missing_train = index_partition(config, cfg['official_train'], cfg.get('train_list'))
    evaluation, missing_eval = index_partition(config, cfg['official_eval'], cfg.get('eval_list'))
    parts = split_sequences(train, evaluation, cfg['split_fractions'], cfg['split_seed'])
    # Statistics run loaders before saving so invalid formats/capacity fail atomically.
    stats = {'missing_image_pairs': len(missing_train) + len(missing_eval), 'missing_examples': (missing_train + missing_eval)[:20], 'partitions': {}}
    cls = {'openlane': 'OpenLaneDataset', 'once': 'ONCEDataset', 'apollo': 'ApolloDataset'}[cfg['name']]
    import datasets
    for name, records in parts.items():
        dataset = getattr(datasets, cls)(config, records)
        lanes = points = annotated_lanes = 0
        for record in records:
            raw_lanes, visibility, _, _ = dataset.parse(record)
            annotated_lanes += len(raw_lanes)
            for p, v in zip(raw_lanes, visibility):
                from datasets.dataset_utils import resample_lane
                _, mask = resample_lane(p, v, dataset.y_steps)
                lanes += int(mask.any()); points += int(mask.sum())
            valid_lanes = sum(resample_lane(p, v, dataset.y_steps)[1].any() for p, v in zip(raw_lanes, visibility))
            if valid_lanes > config['model']['queries']:
                raise ValueError(f'{record["frame_id"]}: {valid_lanes} lanes exceed model.queries')
        stats['partitions'][name] = dict(images=len(records), annotated_lanes=annotated_lanes, lanes=lanes, valid_resampled_points=points,
                                      sequences=len({r['sequence'] for r in records}), scene_categories=dict(Counter(r['scene'] for r in records)))
    save_splits(parts, cfg['manifests'])
    write_json(Path(cfg['manifests']) / 'statistics.json', stats)
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    prepare(load_config(args.config))
