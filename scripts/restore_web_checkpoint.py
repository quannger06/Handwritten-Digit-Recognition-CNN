"""Recover the published inference weights for local FastAPI without retraining."""

import hashlib
import json
import sys

import numpy as np
import torch

from src import config as c
from src.model import DigitCNN
from src.utils import save_checkpoint


def restore():
    target = c.MODELS / "best_model.pth"
    if target.exists():
        sys.exit("A checkpoint already exists. Keeping the current model.")
    folder = c.MODELS / "browser"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    packed = (folder / "weights.f32").read_bytes()
    if hashlib.sha256(packed).hexdigest() != manifest["sha256"]:
        raise ValueError("Invalid weight digest.")
    values = np.frombuffer(packed, dtype="<f4")
    state = {}
    for key, tensor in manifest["tensors"].items():
        start = tensor["offset"]
        state[key] = torch.from_numpy(values[start : start + tensor["size"]].reshape(tensor["shape"]).copy())
    info = json.loads((c.MODELS / "model_info.json").read_text(encoding="utf-8"))
    if (manifest["architecture"], manifest["run_id"], manifest["epoch"]) != (
        c.ARCH,
        info["run_id"],
        info["best_epoch"],
    ):
        raise ValueError("The web model and model description do not match.")
    DigitCNN(info["config"]["dropout"]).load_state_dict(state, strict=True)
    save_checkpoint(
        target,
        {
            "architecture": c.ARCH,
            "run_id": manifest["run_id"],
            "epoch": manifest["epoch"],
            "config": {k: info["config"][k] for k in ("mean", "std", "dropout")},
            "model_state": state,
        },
    )
    print("Restored the trained inference checkpoint to", target)


if __name__ == "__main__":
    restore()
