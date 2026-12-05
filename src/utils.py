"""Device selection, reproducible RNGs and atomic artifact writes."""

import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def setup(seed=42, device="auto"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select --device cpu.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch.device(device)


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        writer(Path(temp))
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda p: p.write_text(json.dumps(data, indent=2), encoding="utf-8"))


def save_checkpoint(path, data):
    atomic_write(path, lambda p: torch.save(data, p))
