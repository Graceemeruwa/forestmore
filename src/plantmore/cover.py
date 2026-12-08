"""Canopy / no canopy map from RGB imagery.

Starter method: threshold on a greenness index. To be replaced or refined with a
trained classifier (tree/shrub, grass, bare soil, water, built-up) once sample
imagery and labelled points are available. Threshold must be checked per flight.
"""

from __future__ import annotations

import numpy as np

from .indices import exg


def canopy_mask(r, g, b, threshold: float = 0.05):
    """True where pixels look like green vegetation (ExG above threshold)."""
    return exg(r, g, b) > threshold


def cover_percent(mask, valid=None) -> float:
    mask = np.asarray(mask, bool)
    valid = np.ones_like(mask) if valid is None else np.asarray(valid, bool)
    n = valid.sum()
    return float(100 * (mask & valid).sum() / n) if n else float("nan")


def change_map(before, after):
    """0 = no canopy both dates, 1 = gained, 2 = lost, 3 = canopy both dates."""
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    out = np.zeros(before.shape, dtype="uint8")
    out[~before & after] = 1
    out[before & ~after] = 2
    out[before & after] = 3
    return out
