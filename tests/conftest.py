"""Fixtures use temporary storage and explicitly synthetic unit-test weights."""

from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.api import create_app
from src import config as c
from src.model import DigitCNN


@pytest.fixture
def drawing():
    image = Image.new("RGB", (120, 85), "white")
    ImageDraw.Draw(image).line([(65, 14), (80, 14), (70, 65)], fill="black", width=5)
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


@pytest.fixture
def model_folder(tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    state = {
        "architecture": c.ARCH,
        "model_state": DigitCNN().state_dict(),
        "run_id": "unit-test",
        "epoch": 1,
        "config": {"mean": c.MEAN, "std": c.STD, "dropout": c.DROPOUT_RATE},
    }
    torch.save(state, folder / "best_model.pth")
    return folder


@pytest.fixture
def client(tmp_path, model_folder):
    with TestClient(create_app(model_folder, tmp_path / "metrics", tmp_path / "test.db")) as active:
        yield active
