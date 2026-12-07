"""Check public CLI parser imports without running any experiments."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    entries = ['train.py', 'calibrate.py', 'evaluate.py', 'infer.py', 'scripts/prepare_dataset.py',
               'scripts/visualize_dataset.py', 'scripts/test_robustness.py', 'scripts/run_ablation.py',
               'scripts/run_all_experiments.py', 'scripts/tune_selection.py', 'scripts/pretrain_2d.py',
               'scripts/statistical_analysis.py', 'scripts/export_tables.py', 'scripts/visualize_failures.py',
               'tools/check_environment.py', 'tools/cache_backbone.py', 'tools/smoke_test.py']
    for entry in entries:
        subprocess.run([sys.executable, entry, '--help'], cwd=root, check=True, capture_output=True)
    for module in ['visualization.cli', 'evaluation.efficiency']:
        subprocess.run([sys.executable, '-m', module, '--help'], cwd=root, check=True, capture_output=True)
    print(f'{len(entries)+2} public CLI entry points passed --help import checks; no experiments started')
