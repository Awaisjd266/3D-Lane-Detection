"""Export measured metric JSONs as CSV tables, retaining explicit missing values."""
import argparse
import csv
import json
from pathlib import Path


def flatten(value, prefix=''):
    row = {}
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(item, dict): row.update(flatten(item, name))
        elif isinstance(item, list): row[name] = json.dumps(item, allow_nan=False)
        else: row[name] = item
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--inputs', nargs='+', required=True)
    p.add_argument('--output', required=True); a = p.parse_args()
    path = Path(a.output)
    if path.exists(): raise FileExistsError(path)
    rows = [{'source': str(file), **flatten(json.loads(Path(file).read_text()))} for file in a.inputs]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader(); writer.writerows(rows)
