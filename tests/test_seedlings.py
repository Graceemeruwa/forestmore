"""Young plant detection: synthetic plants of known size and the tile stitching."""

import json

import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("skimage")
from rasterio.enums import ColorInterp  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from plantmore.seedlings import CSV_COLUMNS, detect_seedlings, find_in_array  # noqa: E402

RES = 0.03
BROWN = (140, 115, 90)
GREEN = (60, 140, 50)


def scene(h=1000, w=1000, plants=(), weeds=(), big=()):
    """Brown ground with round green plants (row, col, diameter m), tiny weeds and one big canopy."""
    rgb = np.zeros((3, h, w), "uint8")
    for i in range(3):
        rgb[i] = BROWN[i]
    yy, xx = np.mgrid[0:h, 0:w]
    for r, c, d in list(plants) + list(weeds) + list(big):
        disk = (yy - r) ** 2 + (xx - c) ** 2 <= (d / 2 / RES) ** 2
        for i in range(3):
            rgb[i][disk] = GREEN[i]
    return rgb


def test_find_in_array_size_filter():
    plants = [(200, 200, 0.6), (200, 600, 1.0), (600, 200, 1.5), (600, 600, 2.0)]
    weeds = [(100, 800, 0.2), (800, 100, 0.25)]                  # under 0.15 m2 -> ignored
    big = [(850, 850, 4.0)]                                        # 12.6 m2 canopy -> ignored
    rgb = scene(plants=plants, weeds=weeds, big=big)
    found = find_in_array(rgb, np.ones(rgb.shape[1:], bool), RES)
    assert len(found) == 4
    areas = sorted(f[2] for f in found)
    expect = sorted(np.pi * (d / 2) ** 2 for _, _, d in plants)
    assert np.allclose(areas, expect, rtol=0.1)


def test_find_ignores_invalid_area():
    rgb = scene(plants=[(200, 200, 1.0)])
    valid = np.zeros(rgb.shape[1:], bool)
    assert find_in_array(rgb, valid, RES) == []


def _write(path, rgb, alpha=True):
    h, w = rgb.shape[1:]
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=4 if alpha else 3, dtype="uint8",
                       crs="EPSG:32631", transform=from_origin(598000, 822700, RES, RES), tiled=True,
                       blockxsize=256, blockysize=256) as d:
        d.write(rgb, [1, 2, 3])
        if alpha:
            a = np.full((h, w), 255, "uint8")
            a[:, :100] = 0
            d.write(a, 4)
            d.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]


@pytest.mark.parametrize("tile", [2048, 250])
def test_detect_seedlings_no_double_count_at_tile_edges(tmp_path, tile):
    # plants placed on tile boundaries (every 250 px) and one in the transparent strip
    plants = [(250, 250, 0.8), (500, 500, 0.8), (750, 250, 1.2), (250, 750, 1.0), (500, 50, 1.0)]
    _write(tmp_path / "o.tif", scene(plants=plants))
    df = detect_seedlings(tmp_path / "o.tif", tmp_path / "s.csv", res=RES, tile_px=tile)
    assert list(df.columns) == CSV_COLUMNS
    assert len(df) == 4                                            # the one under alpha=0 is excluded
    assert df["crown_diameter_m"].between(0.7, 1.3).all()
    assert len(pd.read_csv(tmp_path / "s.csv")) == 4
    assert df["x"].min() > 598000 + 100 * RES


def test_cli(tmp_path, capsys):
    from plantmore.cli import main

    _write(tmp_path / "o.tif", scene(plants=[(300, 300, 1.0)]), alpha=False)
    main(["seedlings", str(tmp_path / "o.tif"), "--out", str(tmp_path / "s.csv")])
    assert json.loads(capsys.readouterr().out)["young_plants"] == 1
