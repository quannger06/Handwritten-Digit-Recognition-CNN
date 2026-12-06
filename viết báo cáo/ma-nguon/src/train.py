"""Train one MNIST candidate, select by validation accuracy and support exact epoch resume."""

import argparse
import logging
import math
import shutil
import time
import uuid

import pandas as pd
import torch
import torch.nn.functional as F

from . import config as c
from .dataset import create_dataloaders, normalize_batch
from .model import DigitCNN, architecture, count_parameters
from .utils import atomic_write, save_checkpoint, setup, write_json


def augment(images):
    """Sample a small independent rotation, zoom and translation for each image."""
    n = len(images)
    values = torch.rand(n, 4, device=images.device) * 2 - 1
    angle = values[:, 0] * math.radians(10)
    scale = 1 + 0.08 * values[:, 1]
    cos, sin = scale * angle.cos(), scale * angle.sin()
    matrix = torch.stack((cos, -sin, values[:, 2] * 0.12, sin, cos, values[:, 3] * 0.12), 1).reshape(n, 2, 3)
    grid = F.affine_grid(matrix, images.size(), align_corners=False)
    return F.grid_sample(images, grid, align_corners=False)


def run_epoch(net, loader, device, optimizer=None, augmentation=False):
    training = optimizer is not None
    net.train(training)
    loss_sum = correct = seen = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            pixels, labels = images.to(device), labels.to(device)
            if training and augmentation:
                inputs = (augment(pixels.float().div(255)) - c.MEAN) / c.STD
            else:
                inputs = normalize_batch(pixels)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = net(inputs)
            loss = F.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(labels)
            correct += (logits.detach().argmax(1) == labels).sum()
            seen += len(labels)
    return loss_sum.item() / seen, correct.item() / seen


def publish(folder):
    """Expose one consistent candidate's checkpoints, history, metadata and curves."""
    from .visualization import training_curves

    best = torch.load(folder / "best_model.pth", map_location="cpu", weights_only=True)
    net = DigitCNN(best["config"]["dropout"]).eval()
    net.load_state_dict(best["model_state"])
    last = torch.load(folder / "last_model.pth", map_location="cpu", weights_only=True)
    if best["run_id"] != last["run_id"]:
        raise ValueError("Candidate checkpoints belong to different runs.")
    for name in ("best_model.pth", "last_model.pth"):
        atomic_write(c.MODELS / name, lambda p, source=folder / name: shutil.copyfile(source, p))
    history = pd.DataFrame(last["history"])
    atomic_write(c.METRICS / "training_history.csv", lambda p: history.to_csv(p, index=False))
    atomic_write(c.RESULTS / "logs" / "training.log", lambda p: shutil.copyfile(folder / "training.log", p))
    training_curves(history, c.FIGURES)
    write_json(
        c.MODELS / "model_info.json",
        {
            "architecture": c.ARCH,
            "experiment": folder.name,
            "run_id": best["run_id"],
            "layers": architecture(net),
            "parameters": count_parameters(net),
            "best_epoch": best["epoch"],
            "epochs": last["epoch"],
            "val_accuracy": best["val_accuracy"],
            "training_seconds": float(history.epoch_time_seconds.sum()),
            "config": best["config"],
            "checkpoint_bytes": (folder / "best_model.pth").stat().st_size,
            "weight_bytes": sum(p.numel() * p.element_size() for p in net.parameters()),
        },
    )


def train(args):
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.learning_rate <= 0
        or not 0 <= args.dropout < 1
        or args.patience < 1
    ):
        raise ValueError("Check epochs, batch size, learning rate, dropout and patience.")
    name = "augmented" if args.augment else "baseline"
    folder = c.EXPERIMENTS / name
    folder.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("digitvision.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    with (folder / "training.log").open(encoding="utf-8", mode="a" if args.resume else "w") as log_file:
        console, journal = logging.StreamHandler(), logging.StreamHandler(log_file)
        logger.addHandler(console)
        logger.addHandler(journal)
        try:
            train_candidate(args, folder, logger)
        finally:
            logger.removeHandler(journal)
            logger.removeHandler(console)


def train_candidate(args, folder, logger):
    device = setup(args.seed, args.device)
    settings = {
        "seed": args.seed,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "augmentation": args.augment,
        "device": str(device),
        "patience": args.patience,
        "mean": c.MEAN,
        "std": c.STD,
    }
    train_loader, val_loader = create_dataloaders(args.batch_size, args.seed)
    model = DigitCNN(args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    run_id = uuid.uuid4().hex
    history, best_accuracy, best_epoch = [], -1, 0
    if args.resume:
        state = torch.load(folder / "last_model.pth", weights_only=True, map_location="cpu")
        if state["config"] != settings:
            raise ValueError("Resume requires the original settings and device.")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        history, best_accuracy, best_epoch = state["history"], state["best_accuracy"], state["best_epoch"]
        run_id = state["run_id"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        train_loader.generator.set_state(state["loader_rng"])
    else:
        import numpy as np

        np.savez_compressed(
            folder / "split_indices.npz",
            train=train_loader.dataset.indices,
            validation=val_loader.dataset.indices,
            seed=args.seed,
        )
    logger.info(
        "Device: %s | Training samples: %d | Validation samples: %d | Model parameters: %d",
        device,
        len(train_loader.dataset),
        len(val_loader.dataset),
        count_parameters(model),
    )
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, device, optimizer, args.augment)
        val_loss, val_acc = run_epoch(model, val_loader, device)
        seconds = time.perf_counter() - start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "learning_rate": args.learning_rate,
                "epoch_time_seconds": seconds,
            }
        )
        logger.info(
            "Epoch %d | Training loss %.5f accuracy %.4f | Validation loss %.5f accuracy %.4f | %.2f s",
            epoch,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            seconds,
        )
        improved = val_acc > best_accuracy
        if improved:
            best_accuracy, best_epoch = val_acc, epoch
        state = {
            "architecture": c.ARCH,
            "run_id": run_id,
            "config": settings,
            "epoch": epoch,
            "val_accuracy": val_acc,
            "best_accuracy": best_accuracy,
            "best_epoch": best_epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "history": history,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
            "loader_rng": train_loader.generator.get_state(),
        }
        if improved:
            save_checkpoint(folder / "best_model.pth", state)
        save_checkpoint(folder / "last_model.pth", state)
        atomic_write(folder / "training_history.csv", lambda p: pd.DataFrame(history).to_csv(p, index=False))
        if epoch - best_epoch >= args.patience:
            break
    if not args.candidate:
        publish(folder)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=c.EPOCHS)
    p.add_argument("--batch-size", type=int, default=c.BATCH_SIZE)
    p.add_argument("--learning-rate", type=float, default=c.LEARNING_RATE)
    p.add_argument("--seed", type=int, default=c.RANDOM_SEED)
    p.add_argument("--dropout", type=float, default=c.DROPOUT_RATE)
    p.add_argument("--patience", type=int, default=c.EARLY_STOPPING_PATIENCE)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--resume", action="store_true", help="Continue the last epoch of this candidate.")
    p.add_argument("--candidate", action="store_true", help="Keep this run in its experiment directory.")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
