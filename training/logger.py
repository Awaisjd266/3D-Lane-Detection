import json
from pathlib import Path
import subprocess
import torch


def gpu_status(device):
    if device.type != 'cuda':
        return {'gpu_utilization_percent': None, 'peak_gpu_memory_bytes': 0}
    utilization = None
    try:
        text = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], timeout=3, text=True)
        utilization = float(text.splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {'gpu_utilization_percent': utilization, 'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(device)}


def log_json(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a', encoding='utf8') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
