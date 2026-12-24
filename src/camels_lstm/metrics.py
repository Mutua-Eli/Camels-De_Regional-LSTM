"""Hydrological performance metrics. Missing values are ignored pairwise."""

from __future__ import annotations

import numpy as np


def _paired(obs, sim) -> tuple[np.ndarray, np.ndarray]:
    obs, sim = np.asarray(obs, dtype=float), np.asarray(sim, dtype=float)
    if obs.shape != sim.shape:
        raise ValueError(f"obs {obs.shape} and sim {sim.shape} must have the same shape")
    ok = np.isfinite(obs) & np.isfinite(sim)
    return obs[ok], sim[ok]


def nse(obs, sim) -> float:
    """Nash-Sutcliffe efficiency: 1 is perfect, 0 is no better than the observed mean."""
    obs, sim = _paired(obs, sim)
    if obs.size == 0 or np.ptp(obs) == 0:
        return float("nan")
    return float(1 - np.sum((obs - sim) ** 2) / np.sum((obs - obs.mean()) ** 2))


def kge(obs, sim) -> float:
    """Kling-Gupta efficiency, 2012 version (variability as a ratio of CVs)."""
    obs, sim = _paired(obs, sim)
    if obs.size == 0 or np.ptp(obs) == 0 or np.ptp(sim) == 0 or obs.mean() == 0 or sim.mean() == 0:
        return float("nan")
    r = np.corrcoef(obs, sim)[0, 1]
    beta = sim.mean() / obs.mean()
    gamma = (sim.std() / sim.mean()) / (obs.std() / obs.mean())
    return float(1 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2))


def pbias(obs, sim) -> float:
    """Percent bias: positive when the model overestimates the total volume."""
    obs, sim = _paired(obs, sim)
    if obs.size == 0 or obs.sum() == 0:
        return float("nan")
    return float(100 * np.sum(sim - obs) / obs.sum())
