"""Shared model, dataset and project paths, independent of the working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"
EXPERIMENTS = RESULTS / "experiments"
DB = ROOT / "database" / "history.db"
IMAGE_SIZE, NUM_CLASSES = 28, 10
BATCH_SIZE, EPOCHS, LEARNING_RATE = 64, 10, 0.001
RANDOM_SEED, DROPOUT_RATE = 42, 0.25
TRAIN_SIZE, VALIDATION_SIZE, TEST_SIZE = 54000, 6000, 10000
EARLY_STOPPING_PATIENCE = 4
MEAN, STD = 0.1307, 0.3081
ARCH = "DigitCNN-v1"
MAX_BYTES, MAX_PIXELS = 5 * 1024**2, 12_000_000
