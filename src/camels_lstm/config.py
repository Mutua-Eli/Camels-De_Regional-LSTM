"""Settings shared by the two notebooks."""

from __future__ import annotations

import os
from pathlib import Path

FEATURE_COLS = ["P", "T"]  # precipitation, temperature
TARGET_COL = "Q"  # discharge
CATCHMENT_COL = "Catchment_ID"
WINDOW = 365  # days of forcing before each prediction

# First and last day of each period. Predictions start WINDOW days after the first day.
PERIODS = {
    "Training": ("1951-01-01", "1991-12-31"),
    "Validation": ("1992-01-01", "2005-12-31"),
    "Testing": ("2006-01-01", "2020-12-31"),
}

# Mean and standard deviation of the training period over the days with observed
# discharge, used to (un)standardise the data. See scripts/prepare_data.py.
STATS = {
    "P": (2.47663033, 4.95532841),  # mm/day
    "T": (7.63262426, 7.42728406),  # deg C
    "Q": (1.10666492, 1.65701115),  # mm/day
}

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"  # weights shipped with the repository
COLAB_DIR = Path("/content/drive/MyDrive/LSTM_Notebook2")


def data_dir() -> Path:
    """Folder with the input files.

    ``CAMELS_LSTM_DATA`` wins; otherwise the Google Drive folder when it is
    mounted (Colab), otherwise ``data/`` in the repository.
    """
    if value := os.environ.get("CAMELS_LSTM_DATA"):
        return Path(value).expanduser()
    if COLAB_DIR.exists():
        return COLAB_DIR
    return Path(__file__).resolve().parents[2] / "data"


def standardize(values, variable: str):
    mean, std = STATS[variable]
    return (values - mean) / std


def unstandardize(values, variable: str):
    mean, std = STATS[variable]
    return values * std + mean
