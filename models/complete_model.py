"""RGB-only lane model. mu/b outputs use metres; normalized outputs feed loss."""
import torch
from torch import nn
from .backbone import Backbone
from .fpn import FPN
from .lane_query_generator import LaneQueries
from .transformer_decoder import LaneDecoder
from .deterministic_head import DeterministicHead
from .probabilistic_head import ProbabilisticHead


class LaneModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.backbone = Backbone(cfg['backbone'], cfg['pretrained'], cfg['frozen_stages'], cfg['freeze_bn'])
        self.fpn = FPN(self.backbone.channels, cfg['dimension'], cfg['feature_levels'])
        self.queries = LaneQueries(cfg['queries'], cfg['points'], cfg['dimension'])
        self.decoder = LaneDecoder(cfg)
        if cfg['kind'] not in ('deterministic', 'probabilistic'):
            raise ValueError(cfg['kind'])
        self.head = ProbabilisticHead(cfg['dimension'], cfg['min_scale']) if cfg['kind'] == 'probabilistic' else DeterministicHead(cfg['dimension'])
        self.register_buffer('coordinate_scale', torch.tensor(cfg['coordinate_scale']))
        if (self.coordinate_scale <= 0).any() or not torch.isfinite(self.coordinate_scale).all():
            raise ValueError('Coordinate normalization scales must be finite and positive')
        self.register_buffer('coordinate_offset', torch.tensor(cfg['coordinate_offset']))
        ref = torch.zeros(cfg['points'], 3)
        ref[:, 1] = torch.linspace(*cfg['forward_range'], cfg['points']) / self.coordinate_scale[1]
        self.register_buffer('coordinate_reference', ref)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.fpn(self.backbone(image))
        points, refs = self.queries(image.shape[0])
        out = self.head(self.decoder(points, refs, features))
        out['mu_normalized'] = out['mu_normalized'] + self.coordinate_reference
        out['mu'] = out['mu_normalized'] * self.coordinate_scale + self.coordinate_offset
        if 'b_normalized' in out:
            out['b'] = out['b_normalized'] * self.coordinate_scale
        out['existence'] = out['existence_logits'].sigmoid()
        out['visibility'] = out['visibility_logits'].sigmoid()
        return out
