"""Inference output bounds and refusal of empty input or missing weights."""

from io import BytesIO

import pytest
from PIL import Image

from src.predict import load_model, predict_digit
from src.preprocessing import ImageInputError


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_probabilities(model_folder, drawing, tmp_path, fmt):
    image = tmp_path / ("digit." + fmt.lower())
    Image.open(BytesIO(drawing)).save(image, fmt)
    result = predict_digit(load_model(model_folder / "best_model.pth"), image, previews=True)
    scores = result["probabilities"]
    assert len(scores) == 10 and sum(scores) == pytest.approx(1)
    assert all(0 <= p <= 1 for p in scores)
    assert 0 <= result["prediction"] <= 9
    assert scores[result["prediction"]] == result["confidence"] == max(scores)
    assert set(result["previews"]) == {"original", "grayscale", "cropped", "final"}


def test_no_model(drawing):
    with pytest.raises(RuntimeError):
        predict_digit(None, drawing)


def test_no_ink(model_folder):
    with pytest.raises(ImageInputError):
        predict_digit(load_model(model_folder / "best_model.pth"), Image.new("L", (28, 28)))
