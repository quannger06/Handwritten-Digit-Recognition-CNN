"""Export the selected PyTorch checkpoint as little-endian float32 weights for the browser."""

import hashlib
import json
from pathlib import Path

import numpy as np

from src import config as c
from src.predict import load_model
from src.utils import atomic_write, write_json


def export():
    model = load_model()
    info = json.loads((c.MODELS / "model_info.json").read_text(encoding="utf-8"))
    if model.checkpoint_key != (info["run_id"], info["best_epoch"]):
        raise ValueError("Model metadata does not match the selected checkpoint.")
    output = c.MODELS / "browser"
    evaluation = json.loads((c.METRICS / "evaluation_results.json").read_text(encoding="utf-8"))
    if (evaluation["run_id"], evaluation["best_epoch"]) != model.checkpoint_key:
        raise ValueError("Evaluate the selected checkpoint before exporting.")
    statistics = json.loads((c.METRICS / "dataset_statistics.json").read_text(encoding="utf-8"))
    metrics = {
        key: evaluation[key]
        for key in ("run_id", "best_epoch", "correct", "samples", "accuracy", "cpu_inference_ms")
    }
    metrics["macro"] = {k: evaluation["macro"][k] for k in ("precision", "recall", "f1-score")}
    write_json(
        output / "dashboard.json",
        {
            "evaluated": True,
            "evaluation": metrics,
            "dataset": {name: {"samples": v["samples"]} for name, v in statistics.items()},
        },
    )
    tensors = {}
    buffer = bytearray()
    for name, parameter in model.named_parameters():
        values = parameter.detach().cpu().numpy().astype("<f4", copy=False)
        tensors[name] = {
            "offset": len(buffer) // 4,
            "shape": list(values.shape),
            "size": int(np.prod(values.shape)),
        }
        buffer.extend(values.tobytes())
    digest = hashlib.sha256(buffer).hexdigest()
    atomic_write(output / "weights.f32", lambda p: Path(p).write_bytes(buffer))
    write_json(
        output / "manifest.json",
        {
            "architecture": c.ARCH,
            "run_id": info["run_id"],
            "epoch": info["best_epoch"],
            "mean": c.MEAN,
            "std": c.STD,
            "sha256": digest,
            "tensors": tensors,
        },
    )
    print(f"Exported {len(buffer):,} bytes from epoch {info['best_epoch']}. SHA-256 {digest}")


if __name__ == "__main__":
    export()
