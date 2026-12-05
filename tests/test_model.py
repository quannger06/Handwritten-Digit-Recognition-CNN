"""Model shape, gradient flow, count and checkpoint round trip."""

import pytest
import torch

from src.model import DigitCNN, architecture, count_parameters
from src.predict import load_model


def test_model_gradient():
    model = DigitCNN()
    scores = model(torch.rand(4, 1, 28, 28))
    assert scores.shape == (4, 10)
    torch.nn.functional.cross_entropy(scores, torch.tensor([1, 2, 3, 4])).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert count_parameters(model) == 105866 < 150000
    assert architecture(model.eval())[-1]["output"] == [10]


def test_invalid_shape():
    with pytest.raises(ValueError):
        DigitCNN()(torch.zeros(1, 3, 28, 28))


def test_roundtrip(model_folder):
    checkpoint = model_folder / "best_model.pth"
    net = load_model(checkpoint)
    reference = DigitCNN().eval()
    reference.load_state_dict(torch.load(checkpoint, weights_only=True)["model_state"])
    sample = torch.rand(3, 1, 28, 28)
    assert torch.equal(net(sample), reference(sample))
