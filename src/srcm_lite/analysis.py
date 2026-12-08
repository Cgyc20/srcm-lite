"""Comparing runs: front position and wave speed, and the histogram distance error."""
from __future__ import annotations

import numpy as np


def front_position(field: np.ndarray, level: float, x: np.ndarray) -> np.ndarray:
    """Right-most point where field (K, T) crosses `level`, at each time, interpolated
    linearly between the last cell above and the next. NaN where nothing reaches it."""
    K, T = field.shape
    pos = np.full(T, np.nan)
    for t in range(T):
        above = np.where(field[:, t] >= level)[0]
        if above.size:
            k = above[-1]
            if k + 1 < K and field[k, t] != field[k + 1, t]:
                f0, f1 = field[k, t], field[k + 1, t]
                pos[t] = x[k] + (f0 - level) / (f0 - f1) * (x[k + 1] - x[k])
            else:
                pos[t] = x[k]
    return pos


def fit_wavespeed(pos: np.ndarray, time: np.ndarray, L: float, lo: float = 0.2, hi: float = 0.8) -> float:
    """Slope of a straight-line fit to the front position while it is between lo*L and
    hi*L (away from the start and the far wall). NaN with fewer than two points."""
    inside = (pos > lo * L) & (pos < hi * L)
    if inside.sum() < 2:
        return float("nan")
    return float(np.polyfit(time[inside], pos[inside], 1)[0])


def normalise(mass: np.ndarray) -> np.ndarray:
    """Turn (n_species, K, T) masses into a histogram over the K compartments at each time."""
    total = mass.sum(axis=1, keepdims=True)
    return mass / np.where(total == 0, 1.0, total)


def hde(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Histogram distance error between two (n_species, K, T) masses: half the L1
    distance of the normalised histograms, (n_species, T)."""
    return 0.5 * np.abs(normalise(p) - normalise(q)).sum(axis=1)
