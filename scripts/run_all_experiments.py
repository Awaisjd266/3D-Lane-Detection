"""Reproducible three-seed experiment matrix. Plan-only unless --execute."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config, write_json


def experiment_plan(cfg, folder, external_config=None):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    commands = []
    for seed in [42, 123, 2026]:
        for kind in ['deterministic', 'probabilistic']:
            run = folder/f'{kind}_{seed}'; run.mkdir(parents=True, exist_ok=True)
            path = run/'config.yaml'
            if path.exists(): raise FileExistsError(path)
            value = copy.deepcopy(cfg); value['model']['kind'] = kind; value['training']['output'] = str(run/'training')
            path.write_text(yaml.safe_dump(value, sort_keys=False))
            checkpoint = str(run/'training/best_model.pth')
            commands.append([sys.executable, 'train.py', '--config', str(path), '--seed', str(seed)])
            commands.append([sys.executable, 'evaluate.py', '--config', str(path), '--checkpoint', checkpoint, '--output', str(run/'uncalibrated')])
            if kind == 'probabilistic':
                for scope in ['point', 'lane', 'sequence']:
                    artifact = str(run/f'{scope}_calibration.json')
                    commands.append([sys.executable, 'calibrate.py', '--config', str(path), '--checkpoint', checkpoint, '--scope', scope, '--output', artifact])
                    for alpha in ['0.1', '0.05', '0.01']:
                        commands.append([sys.executable, 'evaluate.py', '--config', str(path), '--checkpoint', checkpoint, '--calibration', artifact, '--alpha', alpha, '--output', str(run/f'{scope}_{alpha}')])
                scenario = str(run/'scenario_calibration.json')
                commands.append([sys.executable, 'calibrate.py', '--config', str(path), '--checkpoint', checkpoint, '--scenarios', '--output', scenario])
                commands.append([sys.executable, 'evaluate.py', '--config', str(path), '--checkpoint', checkpoint, '--calibration', scenario, '--output', str(run/'scenario_evaluation')])
                commands.append([sys.executable, 'scripts/test_robustness.py', '--config', str(path), '--checkpoint', checkpoint, '--calibration', str(run/'sequence_calibration.json'), '--output', str(run/'robustness')])
                if external_config:
                    commands.append([sys.executable, 'evaluate.py', '--config', external_config, '--checkpoint', checkpoint, '--calibration', str(run/'sequence_calibration.json'), '--output', str(run/'external')])
            commands.append([sys.executable, '-m', 'evaluation.efficiency', '--checkpoint', checkpoint, '--output', str(run/'efficiency.json')])
    write_json(folder/'commands.json', commands)
    return commands


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', required=True)
    p.add_argument('--output', default='outputs/experiment_plan'); p.add_argument('--external-config'); p.add_argument('--execute', action='store_true')
    a = p.parse_args(); commands = experiment_plan(load_config(a.config), a.output, a.external_config)
    print(json.dumps(commands, indent=2))
    if a.execute:
        for command in commands: subprocess.run(command, check=True)
