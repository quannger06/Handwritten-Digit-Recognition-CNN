"""Exercise optimization on two real MNIST batches without writing checkpoints."""

import torch

from src.dataset import create_dataloaders, normalize_batch
from src.model import DigitCNN, count_parameters
from src.utils import setup


def main():
    device = setup()
    train, _ = create_dataloaders()
    net = DigitCNN().to(device)
    optimizer = torch.optim.Adam(net.parameters())
    for batch, (images, labels) in enumerate(train):
        optimizer.zero_grad()
        logits = net(normalize_batch(images.to(device)))
        loss = torch.nn.functional.cross_entropy(logits, labels.to(device))
        loss.backward()
        optimizer.step()
        print("Smoke batch", batch + 1, "loss", loss.item(), "parameters", count_parameters(net))
        if batch == 1:
            break


if __name__ == "__main__":
    main()
