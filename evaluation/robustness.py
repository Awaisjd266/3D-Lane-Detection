"""Appearance-only robustness transforms; camera/3D geometry remains unchanged."""
import numpy as np
import torch
from PIL import Image
from datasets.dataset_utils import photometric, image_tensor


def corruption(name, severity=1, seed=42):
    if not 1 <= severity <= 5: raise ValueError('severity must be 1..5')
    rng = np.random.default_rng(seed)
    configs = {'fog': {'fog': .1*severity}, 'night': {'brightness': 0}, 'brightness': {},
               'blur': {'blur': 3 if severity < 3 else 5}, 'noise': {'noise': .02*severity},
               'compression': {'jpeg_quality': max(5, 90-15*severity)}, 'occlusion': {}}
    if name not in configs: raise ValueError(name)
    def apply(images):
        batch = []
        for tensor in images:
            rgb = (tensor * tensor.new_tensor([.229, .224, .225])[:, None, None] + tensor.new_tensor([.485, .456, .406])[:, None, None]).permute(1, 2, 0).numpy()
            if name == 'night': rgb *= max(.05, 1-.18*severity)
            if name == 'brightness': rgb *= 1+.2*severity
            if name == 'occlusion':
                h, w = rgb.shape[:2]; side = .05+.03*severity
                y, x = int(rng.uniform(.2, .8)*h), int(rng.uniform(.2, .8)*w)
                rgb[y:min(h, y+int(h*side)), x:min(w, x+int(w*side))] = .5
            image = Image.fromarray((rgb.clip(0, 1)*255).astype(np.uint8))
            # Preserve host RNG state while giving each fixture deterministic noise.
            state = np.random.get_state(); np.random.seed(int(rng.integers(0, 2**31)))
            try: image = photometric(image, configs[name])
            finally: np.random.set_state(state)
            batch.append(image_tensor(image))
        return torch.stack(batch)
    return apply
