"""Read the official Torchvision MNIST splits and build reproducible loaders."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Normalize, ToTensor

from . import config as c

NORMALIZE = Compose([ToTensor(), Normalize((c.MEAN,), (c.STD,))])


def load_mnist_dataset(train=True, download=False, root=c.DATA):
    data = MNIST(root=str(root), train=train, download=download, transform=NORMALIZE)
    expected = c.TRAIN_SIZE + c.VALIDATION_SIZE if train else c.TEST_SIZE
    if tuple(data.data.shape) != (expected, 28, 28) or len(data.targets) != expected:
        raise ValueError("Unexpected MNIST image or label dimensions.")
    if data.targets.unique().tolist() != list(range(c.NUM_CLASSES)):
        raise ValueError("MNIST labels must cover digits 0 to 9.")
    return data


def split_dataset(dataset, seed=c.RANDOM_SEED, validation_size=c.VALIDATION_SIZE):
    if not 0 < validation_size < len(dataset):
        raise ValueError("Validation size must leave training samples.")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    return Subset(dataset, indices[validation_size:]), Subset(dataset, indices[:validation_size])


def get_class_distribution(dataset):
    if isinstance(dataset, Subset):
        targets = dataset.dataset.targets[dataset.indices]
    else:
        targets = dataset.targets
    return torch.bincount(targets, minlength=c.NUM_CLASSES).tolist()


def get_dataset_statistics(**splits):
    return {
        name: {"samples": len(data), "classes": get_class_distribution(data), "shape": list(data[0][0].shape)}
        for name, data in splits.items()
    }


class TensorDigits(torch.utils.data.Dataset):
    """Keep training pixels compact and normalize whole batches in the epoch loop."""

    def __init__(self, dataset):
        self.images = dataset.data.unsqueeze(1)
        self.targets = dataset.targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]


def create_dataloaders(batch_size=c.BATCH_SIZE, seed=c.RANDOM_SEED, split_file=None):
    digits = TensorDigits(load_mnist_dataset())
    train, val = split_dataset(digits, seed)
    if split_file is not None:
        np.savez_compressed(split_file, train=train.indices, validation=val.indices, seed=seed)
    rng = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=rng, num_workers=0),
        DataLoader(val, batch_size=batch_size, num_workers=0),
    )


def normalize_batch(images):
    return (images.float().div(255) - c.MEAN) / c.STD
