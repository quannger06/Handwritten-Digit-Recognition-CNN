"""Prepare, train and compare candidates before evaluating the validation winner."""

import argparse
import subprocess
import sys

import pandas as pd
import torch

from src import config as c
from src.train import publish
from src.utils import atomic_write


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], cwd=c.ROOT, check=True)


def select(names):
    rows = []
    for name in names:
        folder = c.EXPERIMENTS / name
        history = pd.read_csv(folder / "training_history.csv")
        best = torch.load(folder / "best_model.pth", weights_only=True, map_location="cpu")
        epoch = best["epoch"]
        rows.append(
            {
                "experiment": name,
                "best_epoch": epoch,
                "epochs": len(history),
                "val_accuracy": best["val_accuracy"],
                "val_loss": history.loc[history.epoch == epoch, "val_loss"].item(),
                "training_seconds": history.epoch_time_seconds.sum(),
                "parameters": sum(v.numel() for v in best["model_state"].values()),
                "checkpoint_bytes": (folder / "best_model.pth").stat().st_size,
            }
        )
    frame = pd.DataFrame(rows)
    atomic_write(c.METRICS / "experiment_summary.csv", lambda p: frame.to_csv(p, index=False))
    winner = max(rows, key=lambda row: row["val_accuracy"])
    print("Validation selection:", winner, flush=True)
    publish(c.EXPERIMENTS / winner["experiment"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=c.EPOCHS)
    p.add_argument("--batch-size", type=int, default=c.BATCH_SIZE)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--baseline-only", action="store_true")
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--skip-training", action="store_true", help="Select from existing named candidates.")
    p.add_argument("--skip-evaluation", action="store_true")
    args = p.parse_args()
    if not args.skip_data:
        run("scripts.download_dataset")
        run("scripts.export_sample_images")
    names = ["baseline"] if args.baseline_only else ["baseline", "augmented"]
    if not args.skip_training:
        run("scripts.smoke_test")
        for name in names:
            run(
                "src.train",
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--device",
                args.device,
                "--candidate",
                *(["--augment"] if name == "augmented" else []),
            )
    select(names)
    if not args.skip_evaluation:
        run("src.evaluate")


if __name__ == "__main__":
    main()
