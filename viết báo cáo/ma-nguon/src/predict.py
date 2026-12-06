"""Load the project's selected checkpoint and classify one PNG or JPEG on CPU."""

import argparse
import json
from time import perf_counter

import torch
from PIL import Image

from . import config as c
from .model import DigitCNN
from .preprocessing import preprocess_image, preview_url


def load_model(path=c.MODELS / "best_model.pth"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["architecture"] != c.ARCH or (state["config"]["mean"], state["config"]["std"]) != (
        c.MEAN,
        c.STD,
    ):
        raise ValueError("Incompatible checkpoint architecture or normalization.")
    model = DigitCNN(state["config"]["dropout"])
    model.load_state_dict(state["model_state"])
    model.checkpoint_key = (state["run_id"], state["epoch"])
    if not all(p.isfinite().all().item() for p in model.parameters()):
        raise ValueError("Checkpoint contains non-finite weights.")
    return model.eval()


def get_class_probabilities(logits):
    return logits.softmax(dim=-1)[0].tolist()


@torch.inference_mode()
def feature_maps(model, source):
    """Render post-ReLU activations in channel order, scaling each channel independently."""
    tensor, _ = preprocess_image(source)
    x = tensor.unsqueeze(0)
    blocks = []
    for layer in model.layers:
        x = layer(x)
        if isinstance(layer, torch.nn.ReLU):
            channels, h, w = x.shape[1:]
            columns = channels // 4
            tile = Image.new("L", (columns * (w + 1) - 1, 4 * (h + 1) - 1), 96)
            for i, channel in enumerate(x[0]):
                pixels = (255 * channel / channel.max().clamp_min(1e-8)).byte().numpy()
                tile.paste(Image.fromarray(pixels), (i % columns * (w + 1), i // columns * (h + 1)))
            blocks.append({"channels": channels, "width": w, "height": h, "image": preview_url(tile)})
            if len(blocks) == 2:
                break
    return {"blocks": blocks}


@torch.inference_mode()
def predict_digit(model, source, previews=False):
    if model is None:
        raise RuntimeError("Model Not Available")
    start = perf_counter()
    tensor, stages = preprocess_image(source)
    prepared = perf_counter()
    scores = model(tensor.unsqueeze(0))
    elapsed = (perf_counter() - prepared) * 1000
    probabilities = get_class_probabilities(scores)
    digit = max(range(10), key=probabilities.__getitem__)
    result = {
        "prediction": digit,
        "confidence": probabilities[digit],
        "probabilities": probabilities,
        "inference_time_ms": elapsed,
        "preprocessing_time_ms": (prepared - start) * 1000,
        "low_confidence": probabilities[digit] < 0.75,
    }
    if previews:
        result["previews"] = {key: preview_url(image) for key, image in stages.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    print(json.dumps(predict_digit(load_model(), parser.parse_args().image), indent=2))
