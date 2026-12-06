"""Decode a single glyph and align its contrast, scale and center with MNIST."""

import base64
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path

import numpy as np
import pyvips
from PIL import Image, ImageOps

from .dataset import NORMALIZE


class ImageInputError(ValueError):
    def __init__(self, message, status=422):
        super().__init__(message)
        self.status = status


def decode_image(source):
    """Return an oriented working image, downsampling large files during decoding."""
    side = 1024
    if isinstance(source, Image.Image):
        image = source.copy()
        image.thumbnail((side, side), Image.Resampling.LANCZOS)
        return ImageOps.exif_transpose(image).convert("RGBA")
    if isinstance(source, (str, Path)):
        try:
            opened = Path(source).open("rb")
        except OSError as exc:
            raise ImageInputError("Could not open the image.", 415) from exc
    elif isinstance(source, (bytes, bytearray, memoryview)):
        opened = BytesIO(source)
    else:
        opened = nullcontext(source)
    with opened as stream:
        stream.seek(0)
        header = stream.read(8)
        if header != b"\x89PNG\r\n\x1a\n" and not header.startswith(b"\xff\xd8\xff"):
            raise ImageInputError("Choose a PNG or JPEG image.", 415)
        stream.seek(0)
        reader = pyvips.SourceCustom()
        reader.on_read(stream.read)
        reader.on_seek(stream.seek)
        try:
            # libvips autorotates and can use JPEG shrink-on-load or sequential PNG decoding.
            thumbnail = pyvips.Image.thumbnail_source(
                reader, side, height=side, size="down", option_string="fail_on=truncated"
            )
            rgb = thumbnail.colourspace("srgb").cast("uchar")
            mode = "RGBA" if rgb.hasalpha() else "RGB"
            return Image.frombytes(mode, (rgb.width, rgb.height), bytes(rgb.write_to_memory())).convert(
                "RGBA"
            )
        except pyvips.Error as exc:
            raise ImageInputError("The image could not be decoded.") from exc


def preprocess_image(source):
    rgba = decode_image(source)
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
