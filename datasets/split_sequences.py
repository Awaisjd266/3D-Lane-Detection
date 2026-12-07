"""Sequence partitions of official training data; official evaluation untouched."""
import csv
import json
from pathlib import Path
import numpy as np
from common import write_json


def split_sequences(records, evaluation, fractions=(.85, .05, .10), seed=42):
    if len(fractions) != 3 or not np.isclose(sum(fractions), 1) or min(fractions) <= 0:
        raise ValueError('Three positive fractions summing to one required')
    seq = sorted({r['sequence'] for r in records})
    if set(seq) & {r['sequence'] for r in evaluation}:
        raise ValueError('Official train/evaluation sequence overlap')
    if len(seq) < 3:
        raise ValueError('At least three independent training sequences required')
    np.random.default_rng(seed).shuffle(seq)
    nval, ncal = max(1, round(len(seq) * fractions[1])), max(1, round(len(seq) * fractions[2]))
    if nval + ncal >= len(seq):
        raise ValueError('Insufficient sequences for requested split fractions')
    groups = {'validation': set(seq[:nval]), 'calibration': set(seq[nval:nval+ncal]), 'train': set(seq[nval+ncal:])}
    result = {name: [r for r in records if r['sequence'] in ids] for name, ids in groups.items()}
    result['evaluation'] = evaluation
    return result


def save_splits(partitions, folder):
    folder = Path(folder)
    if any((folder / f'{name}.json').exists() for name in partitions):
        raise FileExistsError(f'Existing split files in {folder}; use a new manifests directory')
    for name, records in partitions.items():
        write_json(folder / f'{name}.json', records)
        with (folder / f'{name}.csv').open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['frame_id', 'sequence', 'scene', 'image', 'annotation'])
            writer.writeheader()
            writer.writerows({key: r.get(key, '') for key in writer.fieldnames} for r in records)


def assert_disjoint(manifests):
    seen = set()
    for path in manifests:
        seq = {r['sequence'] for r in json.loads(Path(path).read_text())}
        if seen & seq:
            raise ValueError(f'Sequence leakage in {path}: {seen & seq}')
        seen |= seq
