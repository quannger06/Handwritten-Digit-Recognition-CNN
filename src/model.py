"""Two convolutional blocks and a compact classifier producing ten logits."""

import torch
from torch import nn

from . import config as c


class DigitCNN(nn.Module):
    def __init__(self, dropout=c.DROPOUT_RATE):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, c.NUM_CLASSES),
        )

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected a batch with shape N x 1 x 28 x 28.")
        return self.layers(images)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.inference_mode()
def architecture(model):
    x = torch.zeros(1, 1, 28, 28, device=next(model.parameters()).device)
    rows = []
    for layer in model.layers:
        x = layer(x)
        rows.append(
            {
                "name": type(layer).__name__,
                "configuration": str(layer),
                "output": list(x.shape[1:]),
                "parameters": count_parameters(layer),
            }
        )
    return rows


if __name__ == "__main__":
    net = DigitCNN().eval()
    print(net, architecture(net), count_parameters(net), sep="\n")
