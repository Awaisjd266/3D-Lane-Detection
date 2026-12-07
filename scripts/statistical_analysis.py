"""Aggregate actual per-sequence CSVs across seeds and optional paired runs."""
import argparse
import csv
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import write_json
from evaluation.statistics import bootstrap_mean, paired_permutation, summarize_seeds


def sequences(path):
    grouped = {}
    with open(path, newline='') as stream:
        for r in csv.DictReader(stream): grouped.setdefault(r['sequence'], []).append(float(r['risk_m']))
    return {key: float(np.mean(value)) for key, value in grouped.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--paired', help='Comparison CSV paired to first run by sequence')
    p.add_argument('--output', default='outputs/statistics.json'); a = p.parse_args()
    runs = [sequences(path) for path in a.runs]
    result = {'per_run_sequence_bootstrap': [bootstrap_mean(list(r.values())) for r in runs]}
    if len(runs) > 1: result['across_seed'] = summarize_seeds([np.mean(list(r.values())) for r in runs])
    if a.paired: result['paired_test'] = paired_permutation(runs[0], sequences(a.paired))
    write_json(a.output, result)
