import math

import numpy as np
import pytest

from plantmore import cover, indices, planner
from plantmore.flight import Flight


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


def test_green_pixel_scores_higher():
    r, g, b = np.array([60, 120]), np.array([140, 110]), np.array([50, 100])
    assert indices.exg(r, g, b)[0] > indices.exg(r, g, b)[1]
    assert indices.vari(r, g, b)[0] > indices.vari(r, g, b)[1]


def test_change_map_codes():
    before = np.array([0, 0, 1, 1], bool)
    after = np.array([0, 1, 0, 1], bool)
    assert cover.change_map(before, after).tolist() == [0, 1, 2, 3]


def test_rgb_flight_does_not_claim_ndvi(tmp_path):
    p = tmp_path / "flight.yaml"
    p.write_text("date: 2022-03-01\northomosaic: ortho.tif\nbands: [Red, Green, Blue]\n")
    s = Flight.from_yaml(p).supported()
    assert s["ndvi"] is False and s["greenness_rgb"] is True and s["height"] is False
