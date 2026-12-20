"""Sentinel-2 NDVI: maths, offsets, merging, incremental updates and scene reading on local fake COGs."""

import datetime as dt
import json
import types

import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from plantmore import s2  # noqa: E402


def test_offset():
    assert s2.boa_offset("05.00") == 1000 and s2.boa_offset("04.00") == 1000
    assert s2.boa_offset("02.14") == 0 and s2.boa_offset(None) == 0 and s2.boa_offset("x") == 0


def test_scene_stats_masks_clouds_water_and_outside():
    red = np.full((4, 4), 1000, "uint16") + 1000
    nir = np.full((4, 4), 3000, "uint16") + 1000
    scl = np.full((4, 4), 4, "uint8")
    scl[0, :] = 9   # cloud
    scl[1, 0] = 6   # water
    inside = np.ones((4, 4), bool)
    inside[:, 3] = False
    r = s2.scene_stats(red, nir, scl, inside, offset=1000)
    assert r["ndvi"] == pytest.approx(0.5)
    assert r["n_pixels"] == 12 - 3 - 1
    assert r["clear_frac"] == pytest.approx(8 / 12)


def test_scene_stats_without_offset_gives_wrong_ndvi_so_offset_matters():
    red = np.full((2, 2), 2000, "uint16")
    nir = np.full((2, 2), 4000, "uint16")
    scl = np.full((2, 2), 4, "uint8")
    inside = np.ones((2, 2), bool)
    assert s2.scene_stats(red, nir, scl, inside, 1000)["ndvi"] == pytest.approx(0.5)
    assert s2.scene_stats(red, nir, scl, inside, 0)["ndvi"] == pytest.approx(1 / 3)


def test_scene_stats_all_cloud():
    a = np.ones((2, 2), "uint16")
    r = s2.scene_stats(a, a, np.full((2, 2), 9), np.ones((2, 2), bool))
    assert r["n_pixels"] == 0 and np.isnan(r["ndvi"])


def test_merge_days_weights_by_pixels():
    rows = [{"date": "2022-01-05", "ndvi": 0.4, "clear_frac": 0.9, "n_pixels": 100},
            {"date": "2022-01-05", "ndvi": 0.6, "clear_frac": 0.7, "n_pixels": 300},
            {"date": "2022-01-10", "ndvi": 0.5, "clear_frac": 0.8, "n_pixels": 50}]
    m = s2.merge_days(rows)
    assert list(m.columns) == s2.CSV_COLUMNS
    assert m.loc[0, "ndvi"] == pytest.approx(0.55) and m.loc[0, "scenes"] == 2
    assert len(s2.merge_days([])) == 0


def test_monthly():
    d = pd.DataFrame({"date": ["2022-01-05", "2022-01-20", "2022-02-01"], "ndvi": [0.4, 0.6, 0.3]})
    m = s2.monthly(d)
    assert m["ndvi"].tolist() == [0.5, 0.3] and m["n_dates"].tolist() == [2, 1]


def test_start_date(tmp_path):
    p = tmp_path / "s.csv"
    assert s2.start_date(p, "2019-01-01") == "2019-01-01"
    pd.DataFrame({"date": ["2022-03-01", "2022-03-09"], "ndvi": [0.1, 0.2]}).to_csv(p, index=False)
    assert s2.start_date(p, "2019-01-01") == "2022-03-10"


def test_update_csv_appends(tmp_path, monkeypatch):
    p = tmp_path / "s.csv"
    calls = []

    def fake_fetch(boundary, start, end, log=print, **kw):
        calls.append((start, end))
        return [{"date": end, "ndvi": 0.5, "clear_frac": 1.0, "n_pixels": 10}]

    monkeypatch.setattr(s2, "fetch_ndvi", fake_fetch)
    s2.update_csv(None, p, default_start="2022-01-01", end="2022-01-31", log=lambda *a: None)
    df = s2.update_csv(None, p, end="2022-02-28", log=lambda *a: None)
    assert calls == [("2022-01-01", "2022-01-31"), ("2022-02-01", "2022-02-28")]
    assert df["date"].tolist() == ["2022-01-31", "2022-02-28"]


def _cog(path, arr, transform, crs="EPSG:32631"):
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1,
                       dtype=arr.dtype, crs=crs, transform=transform, tiled=True,
                       blockxsize=256, blockysize=256) as d:
        d.write(arr, 1)


def test_read_scene_on_local_files(tmp_path, monkeypatch):
    """Exercises windowing, 20 m SCL resampling, boundary masking and offset on fake scene files."""
    pc = pytest.importorskip("planetary_computer")

    x0, y0 = 597000.0, 824000.0
    tr10 = from_origin(x0, y0, 10, 10)
    tr20 = from_origin(x0, y0, 20, 20)
    red = np.full((512, 512), 2000, "uint16")
    nir = np.full((512, 512), 4000, "uint16")
    scl = np.full((256, 256), 4, "uint8")
    # cloud over the west half of the site (site spans x 597800-598000)
    scl[:, 40:45] = 9
    _cog(tmp_path / "B04.tif", red, tr10)
    _cog(tmp_path / "B08.tif", nir, tr10)
    _cog(tmp_path / "SCL.tif", scl, tr20)
    item = types.SimpleNamespace(
        id="S2_TEST", datetime=dt.datetime(2022, 3, 1),
        properties={"s2:processing_baseline": "05.00"},
        assets={k: types.SimpleNamespace(href=str(tmp_path / f"{k}.tif")) for k in ("B03", "B04", "B08", "B11", "SCL")})
    monkeypatch.setattr(pc, "sign", lambda it: it)
    site = gpd.GeoSeries([box(597800, 823000, 598000, 823200)], crs=32631)
    geom = site.union_all().__geo_interface__
    r = s2._read_scene(item, geom, "EPSG:32631", min_clear=0.1)
    assert r["date"] == "2022-03-01" and r["id"] == "S2_TEST"
    assert r["ndvi"] == pytest.approx((3000 - 1000) / (3000 + 1000))
    # site is 20 x 20 px at 10 m; SCL cols 40-44 (x 597800-597900) cover the west half
    assert r["n_pixels"] == 200
    assert r["clear_frac"] == pytest.approx(0.5)
    assert s2._read_scene(item, geom, "EPSG:32631", min_clear=0.6) is None


def test_cli_s2(tmp_path, monkeypatch, capsys):
    from plantmore.cli import main

    b = tmp_path / "b.geojson"
    gpd.GeoDataFrame(geometry=[box(3.886, 7.438, 3.889, 7.441)], crs=4326).to_file(b, driver="GeoJSON")
    monkeypatch.setattr(s2, "fetch_ndvi", lambda *a, **k: [{"date": "2022-01-02", "ndvi": 0.4, "clear_frac": 1, "n_pixels": 5}])
    main(["s2", "--boundary", str(b), "--out", str(tmp_path / "s.csv"), "--start", "2022-01-01", "--end", "2022-01-31"])
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["dates"] == 1


def test_clean_drops_haze():
    d = pd.DataFrame({"date": ["2022-01-01", "2022-01-06"], "ndvi": [0.01, 0.5]})
    assert s2.clean(d)["ndvi"].tolist() == [0.5]
    assert s2.clean(None) is None


def test_seasonal_groups_dry_season_across_new_year():
    d = pd.DataFrame({"date": ["2023-11-10", "2024-01-15", "2024-03-01", "2024-06-01", "2024-12-05"],
                      "ndvi": [0.4, 0.6, 0.5, 0.8, 0.7]})
    out = s2.seasonal(d)
    s = out.set_index(["year", "season"])
    assert s.loc[(2023, "dry"), "ndvi"] == 0.5 and s.loc[(2023, "dry"), "n_dates"] == 3  # Nov 2023-Mar 2024
    assert s.loc[(2024, "wet"), "ndvi"] == 0.8
    assert s.loc[(2024, "dry"), "ndvi"] == 0.7
    assert out["season"].tolist() == ["dry", "wet", "dry"]                                 # wet before dry each year
    assert len(s2.seasonal(None)) == 0


def _scene(tmp_path, name, ndvi_val, cloud_cols=(), when="2022-11-10", baseline="05.00", x0=597000.0, y0=824000.0,
           water_rows=()):
    """Fake scene files whose NDVI is ndvi_val (offset included), clouds in the given SCL columns,
    water (green brighter than near-infrared) in the given 10 m rows."""
    off = s2.boa_offset(baseline)
    red = np.full((300, 300), 1000 + off, "uint16")
    nir = (red - off) * (1 + ndvi_val) / (1 - ndvi_val) + off
    scl = np.full((150, 150), 4, "uint8")
    for c in cloud_cols:
        scl[:, c] = 9
    green = np.full((300, 300), 900 + off, "uint16")
    swir = np.full((150, 150), 2000 + off, "uint16")           # brighter than green: MNDWI < 0 (land)
    for r in water_rows:
        green[r, :] = 3000 + off                               # brighter than SWIR: MNDWI > 0 (water)
    d = tmp_path / name
    d.mkdir()
    _cog(d / "B03.tif", green, from_origin(x0, y0, 10, 10))
    _cog(d / "B11.tif", swir, from_origin(x0, y0, 20, 20))
    _cog(d / "B04.tif", red, from_origin(x0, y0, 10, 10))
    _cog(d / "B08.tif", nir.astype("uint16"), from_origin(x0, y0, 10, 10))
    _cog(d / "SCL.tif", scl, from_origin(x0, y0, 20, 20))
    return types.SimpleNamespace(id=name, datetime=dt.datetime.fromisoformat(when),
                                 properties={"s2:processing_baseline": baseline},
                                 assets={k: types.SimpleNamespace(href=str(d / f"{k}.tif")) for k in ("B03", "B04", "B08", "B11", "SCL")})


def test_site_grid_10m_snaps_and_pads():
    b = gpd.GeoSeries([box(597803, 823003, 597998, 823197)], crs=32631)
    t, (h, w), crs = s2.site_grid_10m(b)
    assert t.c % 10 == 0 and t.f % 10 == 0 and t.a == 10
    assert t.c <= 597803 - 20 and t.c + w * 10 >= 597998 + 20


def test_scene_ndvi_on_grid_offset_and_clouds(tmp_path):
    it = _scene(tmp_path, "a", 0.6, cloud_cols=[45])
    b = gpd.GeoSeries([box(597800, 823000, 598000, 823200)], crs=32631)
    t, shape, crs = s2.site_grid_10m(b)
    a = s2.scene_ndvi_on_grid(it, t, shape, crs, sign=False)[0]
    assert np.nanmedian(a) == pytest.approx(0.6, abs=0.005)
    # SCL column 45 at 20 m covers x 597900-597920 -> those 10 m pixels are NaN
    col = int((597905 - t.c) / 10)
    assert np.isnan(a[:, col]).all() and np.isfinite(a[:, col + 3]).all()


def test_ndvi_composite_median_and_write(tmp_path):
    scenes = [_scene(tmp_path, "s1", 0.40, when="2022-11-01"), _scene(tmp_path, "s2", 0.60, when="2022-11-11"),
              _scene(tmp_path, "s3", 0.80, cloud_cols=range(0, 150), when="2022-11-21")]   # all cloud
    b = gpd.GeoSeries([box(597800, 823000, 598000, 823200)], crs=32631)
    seen = {}

    def searcher(boundary, start, end, max_cloud):
        seen["window"] = (start, end)
        return scenes

    reader = lambda it, t, sh, crs: s2.scene_ndvi_on_grid(it, t, sh, crs, sign=False)
    comp = s2.ndvi_composite(b, "2022-11-15", days=45, searcher=searcher, reader=reader, log=lambda *a: None)
    assert seen["window"] == ("2022-10-01", "2022-12-30")
    assert np.nanmedian(comp["ndvi"]) == pytest.approx(0.5, abs=0.005)        # median of 0.4 and 0.6
    assert comp["n_obs"].max() == 2 and comp["dates"] == ["2022-11-01", "2022-11-11"]
    s2.write_composite(comp, tmp_path / "out" / "s2_ndvi.tif", tmp_path / "out" / "s2_ndvi.json")
    with rasterio.open(tmp_path / "out" / "s2_ndvi.tif") as r:
        assert r.count == 4 and r.crs.to_epsg() == 32631 and r.res == (10, 10)
    assert json.loads((tmp_path / "out" / "s2_ndvi.json").read_text())["n_scenes"] == 2


def test_ndvi_composite_no_scenes(tmp_path):
    b = gpd.GeoSeries([box(597800, 823000, 598000, 823200)], crs=32631)
    comp = s2.ndvi_composite(b, "2026-12-15", searcher=lambda *a: [], log=lambda *a: None)
    assert np.isnan(comp["ndvi"]).all() and comp["dates"] == []


def test_update_flight_maps_skips_done(tmp_path, monkeypatch):
    for f in ("2022-11", "2026-12"):
        (tmp_path / f).mkdir()
        (tmp_path / f / "summary.json").write_text("{}")
    s2.write_composite({"ndvi": np.zeros((2, 2), "float32"), "n_obs": np.ones((2, 2), "int16"),  # current format
                        "water": np.zeros((2, 2), "float32"), "transform": from_origin(0, 0, 10, 10),
                        "crs": "EPSG:32631", "dates": [], "window": ["a", "b"]}, tmp_path / "2022-11" / "s2_ndvi.tif",
                       tmp_path / "2022-11" / "s2_ndvi.json")
    b = gpd.GeoDataFrame(geometry=[box(597800, 823000, 598000, 823200)], crs=32631)
    calls = []
    monkeypatch.setattr(s2, "ndvi_composite", lambda boundary, center, **kw: calls.append(center) or {
        "ndvi": np.zeros((2, 2), "float32"), "n_obs": np.ones((2, 2), "int16"),
        "transform": from_origin(0, 0, 10, 10), "crs": "EPSG:32631", "dates": [], "window": ["a", "b"]})
    assert s2.update_flight_maps(tmp_path, b, log=lambda *a: None) == ["2026-12"]
    assert calls == ["2026-12-15"]
    # satellite-only month between flights goes under satellite/
    assert s2.update_flight_maps(tmp_path, b, log=lambda *a: None, extra=["2024-12"]) == ["2024-12"]
    assert (tmp_path / "satellite" / "2024-12" / "s2_ndvi.tif").exists()
    assert calls[-1] == "2024-12-15"


def test_composite_records_satellite_water(tmp_path):
    # the site (grid) sits in the scene's top-left; make the top 40 m of the scene water (SCL 6) in two of three scenes
    scenes = [_scene(tmp_path, "w1", 0.6, water_rows=range(0, 300), when="2022-11-01"),
              _scene(tmp_path, "w2", 0.6, water_rows=range(0, 300), when="2022-11-11"),
              _scene(tmp_path, "w3", 0.6, when="2022-11-21")]
    b = gpd.GeoSeries([box(597800, 823000, 598000, 823200)], crs=32631)
    reader = lambda it, t, sh, crs: s2.scene_ndvi_on_grid(it, t, sh, crs, sign=False)
    comp = s2.ndvi_composite(b, "2022-11-15", searcher=lambda *a: scenes, reader=reader, log=lambda *a: None)
    w = comp["water"][np.isfinite(comp["water"])]
    assert w.size and np.allclose(w, 2 / 3)                       # water in 2 of 3 clear looks
    s2.write_composite(comp, tmp_path / "o" / "s2_ndvi.tif")
    with rasterio.open(tmp_path / "o" / "s2_ndvi.tif") as r:
        assert r.count == 4 and np.nanmax(r.read(3)) == pytest.approx(2 / 3)


def test_satellite_months_every_dry_season():
    cfg = {"satellite": {"every_dry_season": True, "from": 2022}}
    flights = ["2022-02", "2022-11", "2026-12"]
    # 2022 and 2026 dry seasons have drone flights; 2027 window not started yet on 2026-12-15
    assert s2.satellite_months(cfg, flights, today="2026-12-15") == ["2023-12", "2024-12", "2025-12"]
    # the 2027 dry season appears once its window has started
    assert "2027-12" in s2.satellite_months(cfg, flights, today="2027-11-05")
    assert s2.satellite_months({"satellite_dates": ["2024-12"]}, flights) == ["2024-12"]
    assert s2.dry_season("2023-02") == 2022 and s2.dry_season("2023-07") == -1


def test_incomplete_map_is_redone(tmp_path, monkeypatch):
    b = gpd.GeoSeries([box(597800, 823000, 598000, 823200)], crs=32631)
    calls = []

    def fake(boundary, center, days=45, log=print, **kw):
        calls.append(center)
        return {"ndvi": np.zeros((2, 2), "float32"), "n_obs": np.ones((2, 2), "int16"),
                "water": np.zeros((2, 2), "float32"), "mndwi": np.zeros((2, 2), "float32"),
                "transform": from_origin(0, 0, 10, 10), "crs": "EPSG:32631", "dates": [],
                "window": ["2026-10-31", "2027-01-29"]}

    monkeypatch.setattr(s2, "ndvi_composite", fake)
    s2.update_flight_maps(tmp_path, b, extra=["2026-12"], today="2026-12-15", log=lambda *a: None)
    s2.update_flight_maps(tmp_path, b, extra=["2026-12"], today="2026-12-22", log=lambda *a: None)   # still open
    s2.update_flight_maps(tmp_path, b, extra=["2026-12"], today="2027-02-01", log=lambda *a: None)   # completes now
    s2.update_flight_maps(tmp_path, b, extra=["2026-12"], today="2027-02-08", log=lambda *a: None)   # done: skipped
    assert calls == ["2026-12-15"] * 3


def test_pending_months_newest_first(tmp_path):
    from plantmore.s2 import pending_months

    assert pending_months(tmp_path, ["2022-12", "2024-12", "2023-12"]) == ["2024-12", "2023-12", "2022-12"]
