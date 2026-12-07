"""Atomic, trusted-local checkpoints including complete RNG/optimizer state."""
import os
import random
from pathlib import Path
import numpy as np
import torch


def save_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, **metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    value = dict(model=model.state_dict(), config=metadata.pop('config', None),
                 optimizer=optimizer.state_dict() if optimizer else None,
                 scheduler=scheduler.state_dict() if scheduler else None,
                 scaler=scaler.state_dict() if scaler else None,
                 rng={'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                      'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, **metadata)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary); os.replace(temporary, path)


def load_checkpoint(path, model=None, optimizer=None, scheduler=None, scaler=None, restore_rng=False):
    # Pickle-backed training checkpoints must come from a trusted source.
    value = torch.load(path, map_location='cpu', weights_only=False)
    if model is not None:
        model.load_state_dict(value['model'])
    for key, obj in [('optimizer', optimizer), ('scheduler', scheduler), ('scaler', scaler)]:
        if obj is not None and value[key] is not None:
            obj.load_state_dict(value[key])
    if restore_rng:
        rng = value['rng']
        random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
        if torch.cuda.is_available() and rng['cuda'] is not None:
            torch.cuda.set_rng_state_all(rng['cuda'])
    return value
