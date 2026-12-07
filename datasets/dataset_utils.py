"""Canonical coordinates: camera origin, x right, y forward, z up, in metres.

Dataset metadata supervises labels/projections; the network receives RGB only.
"""
import io
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

CANONICAL_TO_CAMERA = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)
OPENLANE_TO_CANONICAL = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)


def transform_points(points, matrix):
    """Apply a 3x3 rotation or 4x4 rigid transform to Nx3 points."""
    points, matrix = np.asarray(points), np.asarray(matrix)
    if matrix.shape == (3, 3):
        return points @ matrix.T
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def letterbox(image, resolution, intrinsic=None):
    """Resize without cropping; adjust K using actual rounded x/y resize factors."""
    h, w = resolution
    ow, oh = image.size
    ratio = min(w / ow, h / oh)
    nw, nh = max(1, round(ow * ratio)), max(1, round(oh * ratio))
    left, top = (w - nw) // 2, (h - nh) // 2
    canvas = Image.new('RGB', (w, h), (124, 116, 104))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    affine = np.array([[nw / ow, 0, left], [0, nh / oh, top], [0, 0, 1.]])
    return canvas, None if intrinsic is None else affine @ intrinsic, affine


def resample_lane(points, visibility, y_steps):
    """Piecewise linear y sampling, no extrapolation or bridging invisible gaps.

Nonfinite coordinates are removed before interpolation. A sample is visible only
when both endpoints of its interpolation segment are annotated visible.
"""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    v = np.asarray(visibility, dtype=bool)
    if v.shape != (len(p),):
        raise ValueError('Visibility length does not match lane points')
    finite = np.isfinite(p).all(1)
    p, v = p[finite], v[finite]
    if len(p) < 2:
        return np.zeros((len(y_steps), 3)), np.zeros(len(y_steps), bool)
    order = np.argsort(p[:, 1], kind='stable')
    p, v = p[order], v[order]
    _, unique = np.unique(p[:, 1], return_index=True)
    p, v = p[unique], v[unique]
    if len(p) < 2:
        return np.zeros((len(y_steps), 3)), np.zeros(len(y_steps), bool)
    ys = np.asarray(y_steps)
    out = np.stack([np.interp(ys, p[:, 1], p[:, c]) for c in range(3)], -1)
    i = np.clip(np.searchsorted(p[:, 1], ys, side='right') - 1, 0, len(p) - 2)
    valid = (ys >= p[0, 1]) & (ys <= p[-1, 1]) & v[i] & v[i + 1]
    exact = np.searchsorted(p[:, 1], ys).clip(0, len(p) - 1)
    valid = np.where(np.isclose(ys, p[exact, 1]), v[exact], valid)
    out[~valid] = 0
    return out, valid


def photometric(image, cfg):
    """Label-preserving photometric corruptions, using the seeded NumPy RNG."""
    for name, enhancer in [('brightness', ImageEnhance.Brightness), ('contrast', ImageEnhance.Contrast)]:
        if cfg.get(name, 0):
            image = enhancer(image).enhance(1 + np.random.uniform(-cfg[name], cfg[name]))
    a = np.asarray(image).astype(np.float32) / 255
    if cfg.get('gamma', 0):
        a = a ** np.exp(np.random.uniform(-cfg['gamma'], cfg['gamma']))
    if cfg.get('fog', 0):
        a = (1 - cfg['fog']) * a + cfg['fog']
    if cfg.get('noise', 0):
        a += np.random.normal(0, cfg['noise'], a.shape)
    image = Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))
    length = int(cfg.get('blur', 0))
    if length:
        if length not in (3, 5):
            raise ValueError('Motion blur kernel must be 3 or 5')
        kernel = np.zeros((length, length)); kernel[length // 2] = 1 / length
        image = image.filter(ImageFilter.Kernel((length, length), kernel.ravel().tolist(), scale=1))
    quality = cfg.get('jpeg_quality', 100)
    if quality < 100:
        stream = io.BytesIO(); image.save(stream, format='JPEG', quality=quality)
        stream.seek(0); image = Image.open(stream).convert('RGB')
    return image


def image_tensor(image):
    a = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
    return (a - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]


class LaneDataset(Dataset):
    """Manifest-backed real annotation reader. Subclasses implement parse(record)."""
    def __init__(self, config, manifest, augment=False):
        self.config = config
        self.cfg = config['dataset']
        self.records = json.loads(Path(manifest).read_text(encoding='utf8')) if isinstance(manifest, (str, Path)) else manifest
        self.augment = augment
        lo, hi = config['model']['forward_range']
        self.y_steps = np.linspace(lo, hi, config['model']['points'])

    def __len__(self):
        return len(self.records)

    def annotation(self, record):
        if 'annotation_data' in record:
            return record['annotation_data']
        return json.loads(Path(record['annotation']).read_text(encoding='utf8'))

    def __getitem__(self, index):
        rec = self.records[index]
        lanes, visibility, K, extra = self.parse(rec)
        sampled = [resample_lane(p, v, self.y_steps) for p, v in zip(lanes, visibility)]
        sampled = [(p, v) for p, v in sampled if v.any()]
        n, j = len(sampled), len(self.y_steps)
        if n > self.config['model']['queries']:
            raise ValueError(f'{n} lanes exceed query capacity; increase model.queries (no truncation)')
        points = np.stack([p for p, _ in sampled]) if n else np.zeros((0, j, 3))
        masks = np.stack([v for _, v in sampled]) if n else np.zeros((0, j), bool)
        with Image.open(rec['image']) as source:
            image = source.convert('RGB')
        image, K, _ = letterbox(image, self.cfg['resolution'], K)
        aug = self.cfg.get('augment', {}) if self.augment else {}
        image = photometric(image, aug)
        if np.random.random() < aug.get('flip_probability', 0):
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            points[..., 0] *= -1
            order = np.argsort((points[..., 0] * masks).sum(1) / masks.sum(1).clip(1)) if n else []
            points, masks = points[order], masks[order]
            if K is not None:
                # P'=H K C F: reflects canonical x and image pixels together.
                H = np.array([[-1, 0, image.width - 1], [0, 1, 0], [0, 0, 1.]])
                K = H @ K @ np.diag([-1., 1., 1.])
        target = dict(points=torch.tensor(points, dtype=torch.float32), valid=torch.tensor(masks),
                      visibility=torch.tensor(masks, dtype=torch.float32), sequence=rec['sequence'],
                      scene=rec.get('scene', 'unknown'), image=rec['image'], frame_id=rec['frame_id'],
                      projection=None if K is None else torch.tensor(K @ CANONICAL_TO_CAMERA, dtype=torch.float32),
                      **extra)
        return image_tensor(image), target
