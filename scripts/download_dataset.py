"""Download and validate MNIST through Torchvision; reuse existing IDX files."""

from src import config as c
from src.dataset import get_dataset_statistics, load_mnist_dataset, split_dataset
from src.utils import write_json


def main(seed=c.RANDOM_SEED):
    try:
        original = load_mnist_dataset(download=True)
        test = load_mnist_dataset(train=False, download=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"MNIST preparation failed in {c.DATA}: {exc}") from exc
    train, val = split_dataset(original, seed)
    stats = get_dataset_statistics(training=train, validation=val, testing=test)
    write_json(c.METRICS / "dataset_statistics.json", stats)
    for split, values in stats.items():
        print(split, values)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=c.RANDOM_SEED)
    main(parser.parse_args().seed)
