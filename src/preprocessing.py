"""Decode a single glyph and align its contrast, scale and center with MNIST."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config as c
from .dataset import NORMALIZE


class ImageInputError(ValueError):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def decode_image(source):
    if isinstance(source, Image.Image):
        image = source
    else:
        if isinstance(source, (str, Path)):
            if Path(source).stat().st_size > c.MAX_BYTES:
                raise ImageInputError("Image exceeds the 5 MiB limit.", 413)
            source = Path(source).read_bytes()
        if len(source) > c.MAX_BYTES:
            raise ImageInputError("Image exceeds the 5 MiB limit.", 413)
        try:
            image = Image.open(BytesIO(source))
        except Image.DecompressionBombError as exc:
            raise ImageInputError("Image dimensions are too large.", 413) from exc
        except (OSError, UnidentifiedImageError) as exc:
            raise ImageInputError("Choose a valid PNG or JPEG image.", 415) from exc
        if image.format not in ("PNG", "JPEG"):
            raise ImageInputError("Choose a PNG or JPEG image.", 415)
    if image.width * image.height > c.MAX_PIXELS:
        raise ImageInputError("Image exceeds 12 megapixels.", 413)
    try:
        return ImageOps.exif_transpose(image).convert("RGBA")
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageInputError("The image could not be decoded.") from exc


def preprocess_image(source):
    rgba = decode_image(source)
    rgba.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    alpha = np.asarray(rgba.getchannel("A"))
    intensity = np.asarray(rgba.convert("L"))
    # Transparent drawings may contain either black or white ink.
    opaque = intensity[alpha > 128]
    backdrop = "black" if np.any(alpha < 128) and opaque.size and np.median(opaque) > 127 else "white"
    original = Image.alpha_composite(Image.new("RGBA", rgba.size, backdrop), rgba).convert("RGB")
    gray = original.convert("L")
    raw = np.asarray(gray, dtype=np.float32)
    border = np.concatenate((raw[0], raw[-1], raw[:, 0], raw[:, -1]))
    background = float(np.median(border))
    ink = np.clip(background - raw if background > 127 else raw - background, 0, 255)
    peak = float(ink.max())
    if peak < 16:
        raise ImageInputError("No digit found. Draw one digit with stronger contrast.")
    cleaned = np.where(ink >= max(10, peak * 0.16), ink * (255 / peak), 0).clip(0, 255).astype("uint8")
    foreground = Image.fromarray(cleaned)
    cropped = foreground.crop(foreground.getbbox())
    w, h = cropped.size
    scale = 20 / max(w, h)
    small = cropped.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    weights = np.asarray(small, dtype=np.float64)
    yy, xx = np.indices(weights.shape)
    x = round(13.5 - (xx * weights).sum() / weights.sum())
    y = round(13.5 - (yy * weights).sum() / weights.sum())
    final = Image.new("L", (28, 28))
    final.paste(small, (max(0, min(28 - small.width, x)), max(0, min(28 - small.height, y))))
    return NORMALIZE(final), {"original": original, "grayscale": gray, "cropped": cropped, "final": final}


def preview_url(image):
    image = image.copy()
    image.thumbnail((240, 240), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
