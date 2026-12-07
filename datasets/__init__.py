"""Dataset factory; only explicit training partitions enable augmentation."""
from .openlane_dataset import OpenLaneDataset
from .once_dataset import ONCEDataset
from .apollo_dataset import ApolloDataset


def build_dataset(config, partition):
    from pathlib import Path
    cls = {'openlane': OpenLaneDataset, 'once': ONCEDataset, 'apollo': ApolloDataset}[config['dataset']['name']]
    return cls(config, Path(config['dataset']['manifests']) / f'{partition}.json', augment=partition == 'train')


def collate(batch):
    import torch
    return torch.stack([x[0] for x in batch]), [x[1] for x in batch]
