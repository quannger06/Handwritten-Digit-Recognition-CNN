"""An interrupted two-epoch CPU run reproduces an uninterrupted run on tiny fixtures."""

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from src import train as training


def test_resume_matches_uninterrupted(tmp_path, monkeypatch):
    def loaders(batch_size, seed):
        rng = torch.Generator().manual_seed(seed)
        digits = TensorDataset(
            torch.randint(0, 256, (24, 1, 28, 28), dtype=torch.uint8, generator=rng), torch.arange(24) % 10
        )
        return (
            DataLoader(Subset(digits, list(range(20))), batch_size=batch_size, shuffle=True, generator=rng),
            DataLoader(Subset(digits, list(range(20, 24))), batch_size=batch_size),
        )

    monkeypatch.setattr(training, "create_dataloaders", loaders)
    args = training.parser().parse_args(
        ["--epochs", "2", "--candidate", "--device", "cpu", "--batch-size", "4", "--augment"]
    )
    monkeypatch.setattr(training.c, "EXPERIMENTS", tmp_path / "continuous")
    training.train(args)
    expected = torch.load(tmp_path / "continuous/augmented/last_model.pth", weights_only=True)
    monkeypatch.setattr(training.c, "EXPERIMENTS", tmp_path / "resumed")
    args.epochs = 1
    training.train(args)
    args.epochs, args.resume = 2, True
    training.train(args)
    resumed = torch.load(tmp_path / "resumed/augmented/last_model.pth", weights_only=True)
    assert resumed["epoch"] == 2
    assert len(resumed["history"]) == 2
    assert expected["best_accuracy"] == resumed["best_accuracy"]
    assert all(
        torch.equal(value, resumed["model_state"][key]) for key, value in expected["model_state"].items()
    )
