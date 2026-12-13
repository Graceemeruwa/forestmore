import math

import numpy as np
import pytest

from plantmore import planner


def test_square_spacing_3m():
    assert round(planner.seedlings_per_ha(3)) == 1111


def test_triangular_denser_than_square():
    assert planner.seedlings_per_ha(3, "triangular") == pytest.approx(10_000 / (math.sqrt(3) / 2 * 9))
    assert planner.seedlings_per_ha(3, "triangular") > planner.seedlings_per_ha(3)


def test_seedlings_needed_with_allowance():
    out = planner.seedlings_needed(2.0, 3, "square", 0.15)
    assert out["base"] == 2223
    assert out["total"] == math.ceil(2 * 10_000 / 9 * 1.15)


def test_bad_inputs():
    with pytest.raises(ValueError):
        planner.seedlings_per_ha(0)
    with pytest.raises(ValueError):
        planner.seedlings_per_ha(3, "hexagon")


def test_plantable_mask():
    open_ground = np.array([[1, 1], [1, 0]], bool)
    water = np.array([[0, 1], [0, 0]], bool)
    assert planner.plantable_mask(open_ground, [water]).sum() == 2
