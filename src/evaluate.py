"""Evaluate the validation-selected checkpoint on untouched official MNIST test data."""

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from . import config as c
from .dataset import TensorDigits, load_mnist_dataset, normalize_batch
from .predict import load_model
from .utils import atomic_write, setup, write_json
from .visualization import evaluation_figures, sample_grid


@torch.inference_mode()
def evaluate():
    setup(device="cpu")
    torch.set_num_threads(1)
    model = load_model()
    info = json.loads((c.MODELS / "model_info.json").read_text())
    if model.checkpoint_key != (info["run_id"], info["best_epoch"]):
        raise ValueError("Model metadata does not match the checkpoint. Select the candidate again.")
    dataset = load_mnist_dataset(train=False)
    loader = DataLoader(TensorDigits(dataset), batch_size=128, shuffle=False)
    predictions, confidences = [], []
    total_loss = 0.0
    for images, labels in loader:
        scores = model(normalize_batch(images))
        total_loss += torch.nn.functional.cross_entropy(scores, labels, reduction="sum").item()
        confidence, predicted = scores.softmax(1).max(1)
        predictions.extend(predicted.tolist())
        confidences.extend(confidence.tolist())
    actual, predicted = dataset.targets.numpy(), np.array(predictions)
    correct = int((actual == predicted).sum())
    matrix = confusion_matrix(actual, predicted, labels=range(10))
    metrics = classification_report(actual, predicted, labels=range(10), output_dict=True, zero_division=0)
    frame = pd.DataFrame.from_dict({k: v for k, v in metrics.items() if isinstance(v, dict)}, orient="index")
    frame.index.name = "digit"
    atomic_write(c.METRICS / "classification_report.csv", lambda p: frame.to_csv(p))
    errors = np.flatnonzero(predicted != actual)
    error_rows = pd.DataFrame(
        {
            "index": errors,
            "actual": actual[errors],
            "predicted": predicted[errors],
            "confidence": np.asarray(confidences)[errors],
        }
    )
    atomic_write(c.METRICS / "misclassifications.csv", lambda p: error_rows.to_csv(p, index=False))
    pairs = (
        error_rows.groupby(["actual", "predicted"])
        .size()
        .reset_index(name="count")
        .sort_values(["count", "actual", "predicted"], ascending=[False, True, True])
    )
    evaluation_figures(matrix, frame)
    for indices, fname, title in (
        (range(25), "prediction_samples", "First 25 test predictions"),
        (errors[:25], "misclassified_samples", "Misclassified test digits"),
    ):
        sample_grid(
            (
                (dataset.data[i], f"True {actual[i]} → {predicted[i]}\nScore {confidences[i]:.1%}")
                for i in indices
            ),
            fname,
            title,
        )
    # Single-image forward calls on prepared tensors, warmed up on one CPU thread.
    samples = normalize_batch(dataset.data[:288].unsqueeze(1)).split(1)
    for sample in samples[:32]:
        model(sample)
    start = time.perf_counter()
    for sample in samples[32:]:
        model(sample)
    latency = (time.perf_counter() - start) * 1000 / 256
    result = {
        "run_id": info["run_id"],
        "best_epoch": info["best_epoch"],
        "samples": len(actual),
        "correct": correct,
        "incorrect": len(actual) - correct,
        "accuracy": correct / len(actual),
        "macro": metrics["macro avg"],
        "weighted": metrics["weighted avg"],
        "test_loss": total_loss / len(actual),
        "confusion_matrix": matrix.tolist(),
        "common_errors": pairs.head(5).to_dict("records"),
        "cpu_inference_ms": latency,
        "latency_protocol": "1 CPU thread; 32 warmups; 256 single-image forwards; preprocessing excluded",
        "parameters": info["parameters"],
        "checkpoint_bytes": info["checkpoint_bytes"],
    }
    write_json(c.METRICS / "evaluation_results.json", result)
    print(
        f"Test: {correct}/{len(actual)} correct | accuracy {result['accuracy']:.4%} | macro F1 {result['macro']['f1-score']:.5f} | loss {result['test_loss']:.5f}"
    )


if __name__ == "__main__":
    evaluate()
