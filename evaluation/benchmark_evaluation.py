"""Run an independently installed official evaluator without substituting metrics."""
import subprocess


def run_official(command, cwd=None):
    """Pass a tokenized command (no shell); caller supplies official kit/config paths."""
    if not command:
        raise ValueError('An official evaluator command is required')
    return subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=True).stdout
