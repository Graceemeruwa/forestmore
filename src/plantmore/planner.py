"""Planting planner: seedling numbers from spacing and plantable area."""

from __future__ import annotations

import math

SQ_M_PER_HA = 10_000.0


def seedlings_per_ha(spacing_m: float, layout: str = "square") -> float:
    """Planting density for a given spacing.

    square:     10,000 / s^2           (3 x 3 m -> 1,111 per ha)
    triangular: 10,000 / (0.866 * s^2) (equilateral, rows offset)
    """
    if spacing_m <= 0:
        raise ValueError("spacing must be positive")
    if layout == "square":
        return SQ_M_PER_HA / spacing_m**2
    if layout == "triangular":
        return SQ_M_PER_HA / (math.sqrt(3) / 2 * spacing_m**2)
    raise ValueError(f"unknown layout: {layout}")


def seedlings_needed(
    plantable_ha: float,
    spacing_m: float,
    layout: str = "square",
    replacement_allowance: float = 0.15,
) -> dict:
    """Seedlings to plant on an area, with extra for replacing dead seedlings."""
    if plantable_ha < 0:
        raise ValueError("area cannot be negative")
    if not 0 <= replacement_allowance <= 1:
        raise ValueError("replacement_allowance must be between 0 and 1")
    density = seedlings_per_ha(spacing_m, layout)
    base = plantable_ha * density
    extra = base * replacement_allowance
    return {
        "plantable_ha": plantable_ha,
        "spacing_m": spacing_m,
        "layout": layout,
        "per_ha": round(density),
        "base": math.ceil(base),
        "replacements": math.ceil(extra),
        "total": math.ceil(base + extra),
    }


def plantable_mask(open_ground, exclusions):
    """Plantable = open ground minus every exclusion layer (boolean arrays)."""
    import numpy as np

    mask = np.asarray(open_ground, dtype=bool).copy()
    for layer in exclusions:
        mask &= ~np.asarray(layer, dtype=bool)
    return mask
