"""Load model weights once and expose artifacts belonging to the active run."""

import csv
import json
import logging
import pickle

import torch

from src.model import DigitCNN, architecture, count_parameters
from src.predict import load_model


def read_artifact(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


class RecognitionService:
    def __init__(self, models, metrics):
        self.metrics = metrics
        self.model = None
        self.info = {}
        try:
            checkpoint = models / "best_model.pth"
            self.model = load_model(checkpoint)
            info = read_artifact(models / "model_info.json")
            if (info.get("run_id"), info.get("best_epoch")) == self.model.checkpoint_key:
                self.info = info
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            IndexError,
            EOFError,
            pickle.UnpicklingError,
        ) as exc:
            logging.getLogger(__name__).warning("Checkpoint unavailable: %s", exc)
        template = self.model if self.model is not None else DigitCNN().eval()
        self.structure = {"layers": architecture(template), "parameters": count_parameters(template)}

    def evaluation(self):
        data = read_artifact(self.metrics / "evaluation_results.json")
        if (
            self.model is not None
            and self.info.get("run_id")
            and (data.get("run_id"), data.get("best_epoch"))
            == (self.info["run_id"], self.info.get("best_epoch"))
        ):
            return data
        return {}

    def history(self):
        path = self.metrics / "training_history.csv"
        if not path.exists() or not self.info:
            return []
        with path.open(encoding="utf-8") as file:
            return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def configure_cpu():
    torch.set_num_threads(1)
