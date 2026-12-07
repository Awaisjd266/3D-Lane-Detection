"""Rank actual evaluated frames by matched-lane error and render failure cases."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', required=True)
    p.add_argument('--evaluation', required=True); p.add_argument('--output', default='outputs/failures'); p.add_argument('--top', type=int, default=10)
    a = p.parse_args(); root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root))
    from common import load_config
    from datasets import build_dataset
    import json
    from visualization.plots import uncertainty
    folder = Path(a.evaluation); ranked = {}
    with (folder/'lanes.csv').open(newline='') as stream:
        for row in csv.DictReader(stream): ranked[row['frame_id']] = max(ranked.get(row['frame_id'], 0), float(row['risk_m']))
    ds = build_dataset(load_config(a.config), 'evaluation')
    ids = {record['frame_id']: i for i, record in enumerate(ds.records)}
    for rank, frame in enumerate(sorted(ranked, key=ranked.get, reverse=True)[:a.top], 1):
        prediction = folder/'canonical'/Path(frame).with_suffix('.json')
        destination = Path(a.output)/f'{rank:03d}'
        subprocess.run([sys.executable, 'scripts/visualize_dataset.py', '--config', a.config, '--partition', 'evaluation', '--index', str(ids[frame]), '--prediction', str(prediction), '--output', str(destination)], cwd=root, check=True)
        data = json.loads(prediction.read_text())
        if data.get('reliability'): uncertainty(data, destination/'uncertainty')
    print('Only matched geometric failures are ranked; inspect missed-lane cases separately using detection outputs.')
