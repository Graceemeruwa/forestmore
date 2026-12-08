"""Greenness indices from RGB imagery.

These are relative indicators of greenness, not NDVI. NDVI needs a near-infrared
band and is only computed for multispectral flights.
"""

from __future__ import annotations

import numpy as np


def _norm(r, g, b):
    r, g, b = (np.asarray(x, dtype="float64") for x in (r, g, b))
    total = r + g + b
    with np.errstate(divide="ignore", invalid="ignore"):
        rn, gn, bn = r / total, g / total, b / total
    return rn, gn, bn


def exg(r, g, b):
    """Excess Green: 2g - r - b on chromatic coordinates. Range about -1 to 2."""
    rn, gn, bn = _norm(r, g, b)
    return 2 * gn - rn - bn


def vari(r, g, b):
    """Visible Atmospherically Resistant Index: (G - R) / (G + R - B)."""
    r, g, b = (np.asarray(x, dtype="float64") for x in (r, g, b))
    denom = g + r - b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (g - r) / denom
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -1, 1)


def gli(r, g, b):
    """Green Leaf Index: (2G - R - B) / (2G + R + B)."""
    r, g, b = (np.asarray(x, dtype="float64") for x in (r, g, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (2 * g - r - b) / (2 * g + r + b)


def ndvi(nir, red):
    """NDVI - multispectral flights only."""
    nir, red = np.asarray(nir, "float64"), np.asarray(red, "float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (nir - red) / (nir + red)


INDICES = {"exg": exg, "vari": vari, "gli": gli}
