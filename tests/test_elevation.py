import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("matplotlib")
from rasterio.transform import from_origin  # noqa: E402

from plantmore import elevation as E  # noqa: E402
from test_site import X0, Y0, _write, boundary  # noqa: E402


def _site(root):
    d = root / "2026-12"
    d.mkdir(parents=True)
    t = from_origin(X0 - 10, Y0 + 10, 0.5, 0.5)
    h, w = 160, 240
    cov = np.full((h, w), 10, "uint8")
    cov[:, :120] = 90                                   # west half green, east half open
    _write(d / "green_cover_app.tif", cov, t, "uint8", 255)
    _write(d / "greenness_exg_app.tif", np.full((h, w), 100, "int16"), t, "int16", -32768)
    rgb = np.zeros((3, h, w), "uint8"); rgb[0], rgb[1], rgb[2] = 150, 120, 90
    _write(d / "rgb_display.tif", rgb, t, "uint8", count=3, mask=np.full((h, w), 255, "uint8"))
    (d / "summary.json").write_text(json.dumps({"flight": "2026-12"}))
    boundary(100, 60).to_file(root / "site_boundary.geojson")
    return t, h, w


def _dem(path, t, h, w, trees: bool):
    yy, xx = np.mgrid[0:h, 0:w].astype("float32")
    z = 180 + 0.02 * xx                                   # gentle slope
    if trees:                                             # 7 m crowns, 3 m across, every 4 m, in the green half
        for r in range(4, h, 8):
            for c in range(4, 120, 8):
                d = np.hypot(yy - r, xx - c)
                z = np.where(d < 3, np.maximum(z, 180 + 0.02 * xx + 7 - d), z)
    _write(path, z.astype("float32"), t, "float32", -9999)


@pytest.mark.parametrize("trees,kind", [(True, "surface"), (False, "terrain")])
def test_inspect_tells_surface_from_terrain(tmp_path, trees, kind):
    t, h, w = _site(tmp_path)
    _dem(tmp_path / "DEM.tif", t, h, w, trees)
    info = E.inspect(tmp_path / "DEM.tif", tmp_path, "2026-12", log=lambda *a: None)
    assert info["kind"].startswith(kind), info
    assert info["covered_share_of_site"] == pytest.approx(1.0, abs=0.01)
    assert (tmp_path / "elevation" / "elevation_05m.tif").exists()
    assert (tmp_path / "elevation" / "elevation_preview.png").stat().st_size > 1000


def test_canopy_finds_tree_tops_and_heights(tmp_path):
    t, h, w = _site(tmp_path)
    _dem(tmp_path / "DEM.tif", t, h, w, True)
    info = E.canopy(tmp_path / "DEM.tif", tmp_path, log=lambda *a: None)
    # crowns every 4 m (8 cells) over the green half: 20 x 15 inside the 100 x 60 m site's west part
    import pandas as pd
    tops = pd.read_csv(tmp_path / "elevation" / "tree_tops.csv")
    assert info["trees"] == len(tops) and len(tops) > 100
    assert np.median(tops["height_m"]) == pytest.approx(7, abs=1.0)
    assert (tmp_path / "elevation" / "canopy_height_05m.tif").exists()
