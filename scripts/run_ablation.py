"""Generate explicit ablation configs/commands; execution requires --execute."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config, write_json


def build_ablation(config, output):
    variants = [('backbone', ['resnet34', 'resnet50']), ('decoder_layers', [2, 6]),
                ('queries', [10, 20]), ('points', [20, 25, 40]), ('resolution', [[360, 480], [720, 960]])]
    plans = []
    output = Path(output)
    for key, values in variants:
        for i, value in enumerate(values):
            cfg = copy.deepcopy(config)
            cfg['dataset' if key == 'resolution' else 'model'][key] = value
            name = f'{key}_{i}'
            cfg['training']['output'] = str(output/name/'run')
            path = output/name/'config.yaml'; path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists(): raise FileExistsError(path)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            plans.append([sys.executable, 'train.py', '--config', str(path)])
    write_json(output/'commands.json', plans)
    return plans


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', required=True)
    p.add_argument('--output', default='outputs/ablation_plan'); p.add_argument('--execute', action='store_true')
    a = p.parse_args(); plans = build_ablation(load_config(a.config), a.output)
    print(json.dumps(plans, indent=2))
    if a.execute:
        for command in plans: subprocess.run(command, check=True)
