"""Deterministic disjoint indices, target counts and identical normalization."""

import pytest
import torch
from PIL import Image

from src import config as c
from src.dataset import (
    NORMALIZE,
    TensorDigits,
    get_class_distribution,
    load_mnist_dataset,
    normalize_batch,
    split_dataset,
)


class Tiny:
    data = torch.arange(100, dtype=torch.uint8)[:, None, None].expand(100, 28, 28)
    targets = torch.arange(100) % 10


def test_split():
    dataset = TensorDigits(Tiny())
    a, b = split_dataset(dataset, validation_size=10)
    assert (len(a), len(b)) == (90, 10)
    assert not set(a.indices).intersection(b.indices)
    assert set(a.indices + b.indices) == set(range(100))
    assert a.indices == split_dataset(dataset, validation_size=10)[0].indices
    assert a.indices != split_dataset(dataset, seed=1, validation_size=10)[0].indices
    assert get_class_distribution(dataset) == [10] * 10
    assert sum(get_class_distribution(b)) == 10


@pytest.mark.parametrize("level", [0, 127, 255])
def test_normalization(level):
    sample = torch.full((1, 28, 28), level, dtype=torch.uint8)
    transformed = NORMALIZE(Image.fromarray(sample[0].numpy()))
    assert transformed.shape == (1, 28, 28)
    assert torch.allclose(normalize_batch(sample), transformed)
    assert transformed[0, 0, 0].item() == pytest.approx((level / 255 - c.MEAN) / c.STD)


@pytest.mark.skipif(
    not (c.DATA / "MNIST/raw/train-images-idx3-ubyte").exists(), reason="Optional real MNIST integration"
)
def test_official_partitions():
    train, val = split_dataset(load_mnist_dataset())
    test = load_mnist_dataset(False)
    assert [len(train), len(val), len(test)] == [54000, 6000, 10000]
    assert not set(train.indices) & set(val.indices)
    assert test.targets.unique().tolist() == list(range(10))
    assert test[0][0].shape == (1, 28, 28)
