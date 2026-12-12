import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("skimage")
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from plantmore import chm as C  # noqa: E402


def test_quadkey_matches_bucket_tiles():
    # tiles that exist in the bucket for Awba Dam (listed by the discovery job)
    assert C.quadkey(3.89, 7.44, 9) == "122220303"
    assert C.quadkey(3.89, 7.44, 10) == "1222203031"
    b = gpd.GeoSeries([box(3.8864, 7.4372, 3.8942, 7.4445)], crs=4326)
    assert C.tiles_for(b) == ["1222203031"]


def _fake_tile(path):
    """A Web-Mercator tile around the site with a 12 m tree and an 8 m tree, ground elsewhere."""
    from pyproj import Transformer

    x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(3.8903, 7.4408)
    res = 1.1943
    w = h = 900
    t = from_origin(x - w / 2 * res, y + h / 2 * res, res, res)
    a = np.zeros((h, w), "uint8")
    yy, xx = np.mgrid[0:h, 0:w]
    for (r, c, ht) in [(400, 400, 12), (500, 480, 8)]:
        d = np.hypot(yy - r, xx - c)
        a = np.maximum(a, np.where(d < 4, np.clip(ht - d, 0, None), 0).astype("uint8"))
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="uint8", crs="EPSG:3857",
                       transform=t, tiled=True, blockxsize=256, blockysize=256) as d:
        d.write(a, 1)


def test_read_and_tops_and_build(tmp_path):
    tile = tmp_path / "tile.tif"
    _fake_tile(tile)
    b = gpd.GeoDataFrame(geometry=[box(3.8880, 7.4390, 3.8925, 7.4425)], crs=4326)
    meta = tmp_path / "meta.geojson"
    gpd.GeoDataFrame({"acq_date": ["2020-01-03", "2019-05-01"]},
                     geometry=[box(3.88, 7.43, 3.90, 7.45), box(10, 10, 11, 11)], crs=4326).to_file(meta, driver="GeoJSON")
    chm, t, crs = C.read_chm(b, url_for=lambda qk: str(tile))
    assert crs == "EPSG:32631" and t.a == 1.0
    assert np.nanmax(chm) == pytest.approx(12, abs=1.5)
    tops = C.tree_tops(chm, t)
    assert len(tops) == 2 and sorted(np.round(tops[:, 2])) == pytest.approx([8, 12], abs=1.5)
    s = C.summary(chm)
    assert 0 < s["canopy_2m_pct"] < 1 and s["max_height_m"] == pytest.approx(12, abs=1.5)
    (tmp_path / "res").mkdir()
    assert C.build(tmp_path / "res", b, url_for=lambda qk: str(tile), meta_for=lambda qk: str(meta), log=lambda *a: None)
    info = json.loads((tmp_path / "res" / "meta_chm.json").read_text())
    assert info["imagery_dates"] == ["2020-01-03"] and info["tree_tops_5m"] == 2
    assert not C.build(tmp_path / "res", b, url_for=lambda qk: str(tile), meta_for=lambda qk: str(meta))   # skip existing
