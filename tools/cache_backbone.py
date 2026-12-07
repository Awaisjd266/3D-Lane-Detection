"""Explicit small ImageNet weight download, separate from model construction."""
import argparse
from torchvision.models import ResNet34_Weights, ResNet50_Weights

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--backbone', choices=['resnet34', 'resnet50'], default='resnet50')
    a = p.parse_args()
    (ResNet50_Weights if a.backbone == 'resnet50' else ResNet34_Weights).DEFAULT.get_state_dict(progress=True, check_hash=True)
