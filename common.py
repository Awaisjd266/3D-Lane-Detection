"""Configuration, strict JSON, and shared command-line helpers."""
import copy
import hashlib
import json
from pathlib import Path
import yaml
import torch


def merge(a, b):
    result = copy.deepcopy(a)
    for key, value in b.items():
        result[key] = merge(result.get(key, {}), value) if isinstance(value, dict) else value
    return result


def load_config(path):
    """Resolve YAML includes relative to the including file."""
    path = Path(path)
    value = yaml.safe_load(path.read_text(encoding='utf8'))
    base = {}
    for item in value.pop('include', []):
        base = merge(base, load_config(path.parent / item))
    return merge(base, value)


def write_json(path, value):
    """Strict JSON; nonfinite numbers must be represented explicitly by callers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def device_for(request='auto'):
    if request == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(request)
