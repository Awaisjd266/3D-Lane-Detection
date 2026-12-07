"""Pure PyTorch multiscale deformable image sampling, not official LATR MSDA.

Each point predicts head/level/sample offsets and softmax attention weights.
References are learned image coordinates, refined after each layer; no camera
calibration, depth sensor, or ground-plane estimation enters model.forward.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class DeformableCrossAttention(nn.Module):
    def __init__(self, dimension, heads, levels, samples):
        super().__init__()
        if dimension % heads:
            raise ValueError('dimension must be divisible by heads')
        self.heads, self.levels, self.samples = heads, levels, samples
        self.offset = nn.Linear(dimension, heads * levels * samples * 2)
        self.attention = nn.Linear(dimension, heads * levels * samples)
        self.value = nn.ModuleList(nn.Conv2d(dimension, dimension, 1) for _ in range(levels))
        self.output = nn.Linear(dimension, dimension)
        nn.init.zeros_(self.offset.weight)
        angles = torch.arange(heads) * (2 * torch.pi / heads)
        rays = torch.stack((angles.cos(), angles.sin()), -1)[:, None, None, :]
        radii = torch.arange(1, samples + 1)[None, None, :, None]
        with torch.no_grad():
            self.offset.bias.copy_((rays * radii).expand(heads, levels, samples, 2).flatten())

    def forward(self, queries, references, features):
        b, q, j, d = queries.shape
        h, l, s = self.heads, self.levels, self.samples
        offsets = self.offset(queries).view(b, q*j, h, l, s, 2)
        weights = self.attention(queries).view(b, q*j, h, l*s).softmax(-1).view(b, q*j, h, l, s)
        output = queries.new_zeros(b, q*j, h, d // h)
        for level, (feature, conv) in enumerate(zip(features, self.value)):
            fh, fw = feature.shape[-2:]
            value = conv(feature).reshape(b, h, d // h, fh, fw).flatten(0, 1)
            grid = references.reshape(b, q*j, 1, 1, 2) + offsets[:, :, :, level] / queries.new_tensor([fw, fh])
            grid = grid.permute(0, 2, 1, 3, 4).reshape(b*h, q*j, s, 2) * 2 - 1
            # CPU grid_sample and full precision accumulation are reliable under AMP too.
            sampled = F.grid_sample(value.float(), grid.float(), align_corners=False, padding_mode='zeros')
            sampled = sampled.view(b, h, d // h, q*j, s).permute(0, 3, 1, 4, 2)
            output = output + (sampled.to(queries.dtype) * weights[:, :, :, level, :, None]).sum(3)
        return self.output(output.reshape(b, q, j, d))


class DecoderLayer(nn.Module):
    def __init__(self, dimension, heads, levels, samples):
        super().__init__()
        self.self_attention = nn.MultiheadAttention(dimension, heads, batch_first=True, dropout=0)
        self.cross_attention = DeformableCrossAttention(dimension, heads, levels, samples)
        self.ffn = nn.Sequential(nn.Linear(dimension, dimension*4), nn.GELU(), nn.Linear(dimension*4, dimension))
        self.norms = nn.ModuleList(nn.LayerNorm(dimension) for _ in range(3))
        self.reference_update = nn.Linear(dimension, 2)

    def forward(self, points, reference, *features):
        lane = points.mean(2)
        update, _ = self.self_attention(lane, lane, lane, need_weights=False)
        points = self.norms[0](points + update[:, :, None])
        points = self.norms[1](points + self.cross_attention(points, reference, features))
        points = self.norms[2](points + self.ffn(points))
        reference = (torch.logit(reference.clamp(.0001, .9999)) + self.reference_update(points)).sigmoid()
        return points, reference


class LaneDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(cfg['dimension'], cfg['heads'], cfg['feature_levels'], cfg['sampling_points']) for _ in range(cfg['decoder_layers']))
        self.checkpointing = cfg.get('checkpointing', False)

    def forward(self, points, references, features):
        for layer in self.layers:
            if self.training and self.checkpointing:
                points, references = checkpoint(layer, points, references, *features, use_reentrant=False)
            else:
                points, references = layer(points, references, *features)
        return points
