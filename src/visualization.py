"""Generate print-ready figures exclusively from observed samples and metrics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from . import config as c

BLUE, TEAL = "#2563eb", "#008375"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
        "axes.titlesize": 13,
        "font.size": 10,
    }
)


def finish(fig, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / (name + ".png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training_curves(frame, directory):
    for key, title in (("accuracy", "Accuracy"), ("loss", "Cross-entropy loss")):
        fig, ax = plt.subplots(figsize=(7, 4))
        for column, label, color in (("train_", "Training", BLUE), ("val_", "Validation", TEAL)):
            ax.plot(frame["epoch"], frame[column + key], "o-", label=label, color=color)
        ax.set(xlabel="Epoch", ylabel=title, title=f"{title} across epochs", xticks=frame.epoch)
        ax.legend()
        finish(fig, directory, "training_" + key)


def sample_grid(items, name, title, directory=c.FIGURES):
    items = list(items)[:25]
    fig, axes = plt.subplots(
        max(1, (len(items) + 4) // 5), 5, squeeze=False, figsize=(9, max(2.4, 2 * ((len(items) + 4) // 5)))
    )
    fig.suptitle(title)
    for ax in axes.flat:
        ax.axis("off")
    if not items:
        axes.flat[2].text(0.5, 0.5, "No samples", ha="center")
    for ax, (image, caption) in zip(axes.flat, items, strict=False):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(caption, fontsize=9)
    finish(fig, directory, name)


def distribution(stats):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (key, data) in enumerate(stats.items()):
        ax.bar(
            np.arange(10) + (i - 1) * 0.26,
            data["classes"],
            width=0.26,
            label=f"{key.title()} (n={data['samples']:,})",
            color=[BLUE, TEAL, "#ed9d3b"][i],
        )
    ax.set(xticks=range(10), xlabel="Digit", ylabel="Images", title="Class counts by split")
    ax.legend()
    finish(fig, c.FIGURES, "class_distribution")


def evaluation_figures(matrix, report):
    fig, ax = plt.subplots(figsize=(7.4, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set(xlabel="Predicted label", ylabel="Actual label", title="MNIST test confusion matrix")
    finish(fig, c.FIGURES, "confusion_matrix")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    report.loc[[str(i) for i in range(10)], ["precision", "recall", "f1-score"]].plot.bar(
        ax=ax, color=[BLUE, TEAL, "#ed9d3b"], rot=0
    )
    ax.set(xlabel="Digit", ylabel="Score", ylim=(0, 1.06), title="Classification performance by digit")
    ax.legend(loc="lower right")
    finish(fig, c.FIGURES, "precision_recall_f1")
