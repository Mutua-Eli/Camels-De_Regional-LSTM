"""Network definition, loading and prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import FEATURE_COLS, MODELS_DIR, WINDOW, unstandardize
from .data import make_windows, valid_samples


def build_model(hidden_units: int, window: int = WINDOW, n_features: int = len(FEATURE_COLS)):
    """One LSTM layer followed by a linear output: 365 days in, one discharge out."""
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(window, n_features)),
            tf.keras.layers.LSTM(hidden_units, activation="tanh"),
            tf.keras.layers.Dense(1, activation="linear"),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def load_trained_model(folder: Path, name: str = "LSTM128_P_T.keras"):
    """Load ``name`` from ``folder``, else the weights shipped in ``models/``.

    ``folder`` may also hold the ``config.json`` + ``model.weights.h5`` pair the file unzips to.
    """
    import tensorflow as tf

    folder = Path(folder)
    for candidate in (folder / name, folder / "results" / name):
        if candidate.exists():
            return tf.keras.models.load_model(candidate, compile=False)
    config, weights = folder / "config.json", folder / "model.weights.h5"
    if config.exists() and weights.exists():
        model = tf.keras.models.model_from_json(config.read_text())
        model.load_weights(weights)
        return model
    if (MODELS_DIR / name).exists():
        return tf.keras.models.load_model(MODELS_DIR / name, compile=False)
    raise FileNotFoundError(f"no {name} and no config.json + model.weights.h5 in {folder}")


def predict_discharge(model, X: np.ndarray, window: int = WINDOW, batch_size: int = 1024):
    """Discharge (mm/day) for every day after the first ``window`` days.

    ``X`` holds standardised P and T. Days whose window contains a gap are NaN.
    """
    windows = make_windows(np.asarray(X, dtype=np.float32), window)
    out = np.full(len(windows), np.nan)
    ok = ~np.isnan(windows).any(axis=(1, 2))
    if ok.any():
        predicted = model.predict(windows[ok], batch_size=batch_size, verbose=0).ravel()
        out[ok] = unstandardize(predicted.astype(float), "Q")
    return out


def predict_catchment(model, X, Q, window: int = WINDOW, batch_size: int = 1024):
    """Observed and predicted discharge (mm/day) on the days where both exist."""
    windows, targets = valid_samples(X, Q, window)
    if len(targets) == 0:
        return np.array([]), np.array([])
    predicted = model.predict(windows, batch_size=batch_size, verbose=0).ravel()
    return unstandardize(targets.astype(float), "Q"), unstandardize(predicted.astype(float), "Q")
