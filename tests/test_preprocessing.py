"""Contrast polarity, transparency, geometry and invalid bytes."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.preprocessing import ImageInputError, preprocess_image


@pytest.mark.parametrize(
    ("mode", "background", "stroke"),
    [
        ("RGB", "white", "black"),
        ("RGB", "black", "white"),
        ("RGB", "yellow", "blue"),
        ("RGBA", (0, 0, 0, 0), (0, 0, 0, 255)),
        ("RGBA", (0, 0, 0, 0), (255, 255, 255, 255)),
    ],
)
@pytest.mark.parametrize("size", [(81, 90), (240, 320)])
def test_centering(mode, background, stroke, size):
    image = Image.new(mode, size, background)
    ImageDraw.Draw(image).line([(9, 4), (25, 4), (15, 43)], fill=stroke, width=3)
    tensor, stages = preprocess_image(image)
    assert tensor.shape == (1, 28, 28)
    a = np.asarray(stages["final"])
    yy, xx = np.indices(a.shape)
    assert abs((xx * a).sum() / a.sum() - 13.5) < 1
    assert abs((yy * a).sum() / a.sum() - 13.5) < 1
    bbox = stages["final"].getbbox()
    assert max(bbox[2] - bbox[0], bbox[3] - bbox[1]) == 20


@pytest.mark.parametrize("color", ["black", "white", "gray"])
def test_blank(color):
    with pytest.raises(ImageInputError, match="No digit"):
        preprocess_image(Image.new("RGB", (40, 40), color))


def test_wrong_format():
    buf = BytesIO()
    Image.new("L", (32, 32)).save(buf, "GIF")
    with pytest.raises(ImageInputError) as exc:
        preprocess_image(buf.getvalue())
    assert exc.value.status == 415


def test_truncated(drawing):
    with pytest.raises(ImageInputError):
        preprocess_image(drawing[: len(drawing) // 2])
