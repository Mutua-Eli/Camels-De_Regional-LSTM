"""Convert daily tables into LSTM input sequences."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .config import CATCHMENT_COL, FEATURE_COLS, TARGET_COL

Arrays = dict[str, tuple[np.ndarray, np.ndarray]]


def build_catchment_arrays(input_df: pd.DataFrame, target_df: pd.DataFrame) -> Arrays:
    """Split the long tables into one (forcing, discharge) pair per catchment.

    Rows are matched by date, so a day missing from one table cannot shift the
    other. Days without an observed discharge are kept with a missing target.
    """
    target = target_df[[CATCHMENT_COL, "Date", TARGET_COL]]
    merged = input_df.merge(target, on=[CATCHMENT_COL, "Date"], how="left", validate="one_to_one")
    return {
        cid: (
            group[FEATURE_COLS].to_numpy(np.float32),
            group[TARGET_COL].to_numpy(np.float32),
        )
        for cid, group in merged.groupby(CATCHMENT_COL, sort=False)
    }


def make_windows(X: np.ndarray, window: int) -> np.ndarray:
    """Overlapping windows as (samples, window, features).

    Window ``i`` holds days ``i .. i + window - 1`` and predicts day
    ``i + window``, so the forcing of the predicted day itself is not used.
    """
    if len(X) <= window:
        return np.empty((0, window, X.shape[1]), dtype=np.float32)
    return sliding_window_view(X, window, axis=0)[:-1].transpose(0, 2, 1)


def valid_samples(X: np.ndarray, Q: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows and targets without any missing value."""
    windows = make_windows(X, window)
    targets = Q[window:]
    ok = ~(np.isnan(windows).any(axis=(1, 2)) | np.isnan(targets))
    return windows[ok], targets[ok]


def sequence_generator(arrays: Arrays, window: int, rng=None) -> Iterator[tuple]:
    """Yield (window, target) pairs forever, visiting catchments in random order."""
    rng = rng or np.random.default_rng()
    catchments = list(arrays)
    if not any(len(valid_samples(*arrays[c], window)[1]) for c in catchments):
        raise ValueError(f"no catchment has a complete {window}-day window")
    while True:
        rng.shuffle(catchments)
        for cid in catchments:
            yield from zip(*valid_samples(*arrays[cid], window), strict=True)


def make_dataset(arrays: Arrays, window: int, batch_size: int, shuffle: int = 0, seed=None):
    """Wrap the generator in a batched, infinite ``tf.data.Dataset``."""
    import tensorflow as tf

    rng = np.random.default_rng(seed)
    n_features = next(iter(arrays.values()))[0].shape[1]
    dataset = tf.data.Dataset.from_generator(
        lambda: sequence_generator(arrays, window, rng),
        output_signature=(
            tf.TensorSpec((window, n_features), tf.float32),
            tf.TensorSpec((), tf.float32),
        ),
    )
    if shuffle:
        dataset = dataset.shuffle(shuffle, seed=seed)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
