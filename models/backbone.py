"""Torchvision ResNet hierarchical features; explicit cached-weight fallback."""
import logging
from pathlib import Path
from urllib.parse import urlparse
import torch
from torch import nn
from torchvision import models


class Backbone(nn.Module):
    def __init__(self, name='resnet50', pretrained=True, frozen_stages=0, freeze_bn=True):
        super().__init__()
        if name not in ('resnet34', 'resnet50'):
            raise ValueError(name)
        weights = getattr(models, 'ResNet50_Weights' if name == 'resnet50' else 'ResNet34_Weights').DEFAULT
        cached = Path(torch.hub.get_dir()) / 'checkpoints' / Path(urlparse(weights.url).path).name
        self.pretrained_loaded = bool(pretrained and cached.exists())
        if pretrained and not cached.exists():
            logging.warning('ImageNet weights not cached: using RANDOM initialization. Run tools/cache_backbone.py before research training.')
        net = getattr(models, name)(weights=weights if self.pretrained_loaded else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.channels = [128, 256, 512] if name == 'resnet34' else [512, 1024, 2048]
        self.freeze_bn = freeze_bn
        self.set_frozen_stages(frozen_stages)

    def set_frozen_stages(self, count):
        """0 unfreezes all; 1 freezes stem; 2..5 additionally freeze stages."""
        if not 0 <= count <= 5:
            raise ValueError('frozen_stages must be 0..5')
        self.frozen_stages = count
        for i, module in enumerate([self.stem, *self.stages]):
            module.requires_grad_(i >= count)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        for i, module in enumerate([self.stem, *self.stages]):
            if i < self.frozen_stages:
                module.eval()
        if self.freeze_bn:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, image):
        x, outputs = self.stem(image), []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i >= 1:
                outputs.append(x)
        return outputs
