"""Export real examples, class frequencies and a worked preprocessing sequence."""

import matplotlib
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config as c
from src.dataset import get_dataset_statistics, load_mnist_dataset, split_dataset
from src.preprocessing import preprocess_image
from src.visualization import distribution, finish, sample_grid


def main(seed=c.RANDOM_SEED):
    original = load_mnist_dataset()
    train, val = split_dataset(original, seed)
    # The reference strip uses the first example of each label in the training fold.
    strip = Image.new("RGB", (280, 34), "#132c3d")
    seen = set()
    for index in train.indices:
        label = int(original.targets[index])
        if label not in seen:
            ink = Image.fromarray(original.data[index].numpy())
            strip.paste(ImageOps.colorize(ink, "#132c3d", "#bce9ec"), (28 * label, 3))
            seen.add(label)
            if len(seen) == 10:
                break
    destination = c.ROOT / "frontend/static/images"
    destination.mkdir(parents=True, exist_ok=True)
    strip.save(destination / "mnist-strip.png")
    test = load_mnist_dataset(False)
    distribution(get_dataset_statistics(training=train, validation=val, testing=test))
    sample_grid(
        ((original.data[i], f"Label {int(original.targets[i])}") for i in train.indices[:25]),
        "dataset_samples",
        "MNIST training examples",
    )
    i = train.indices[0]
    _, stages = preprocess_image(Image.fromarray(original.data[i].numpy()))
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.6))
    fig.suptitle(f"Preprocessing a training image of digit {int(original.targets[i])}")
    for ax, (name, image) in zip(axes, stages.items(), strict=False):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name.title())
        ax.axis("off")
    finish(fig, c.FIGURES, "preprocessing_comparison")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=c.RANDOM_SEED)
    main(parser.parse_args().seed)
