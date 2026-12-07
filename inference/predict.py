"""Load a checkpoint with its own architecture; RGB is the sole model input."""
import copy
import torch
from models import LaneModel
from common import device_for
from training.checkpoint import load_checkpoint


def load_model(checkpoint, device='auto'):
    saved = load_checkpoint(checkpoint)
    cfg = copy.deepcopy(saved['config'])
    cfg['model']['pretrained'] = False
    model = LaneModel(cfg['model'])
    model.load_state_dict(saved['model'])
    model.to(device_for(device)).eval().requires_grad_(False)
    return model, saved


@torch.inference_mode()
def predict(model, images):
    return model(images.to(next(model.parameters()).device))
