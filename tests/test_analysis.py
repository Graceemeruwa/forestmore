"""Image analysis jobs, run end to end on small fake rasters standing in for Planetary Computer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("sklearn")
import geopandas as gpd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from plantmore import analysis as A  # noqa: E402

CRS = "EPSG:32631"
X0, Y0, N = 600000, 820000, 60          # 600 m square, 10 m pixels


def _tif(path, arr, dtype):
    with rasterio.open(path, "w", driver="GTiff", height=N, width=N, count=1, dtype=dtype, crs=CRS,
                       transform=from_origin(X0, Y0, 10, 10), nodata=0) as o:
        o.write(arr.astype(dtype), 1)
    return str(path)


def _fake(tmp_path):
    """Left half trees, right top built-up, right bottom water."""
    rr, cc = np.mgrid[0:N, 0:N]
    wc = np.where(cc < N // 2, 10, np.where(rr < N // 2, 50, 80))
    refl = {"B02": {10: 300, 50: 1400, 80: 500}, "B03": {10: 600, 50: 1500, 80: 700},
            "B04": {10: 400, 50: 1600, 80: 400}, "B08": {10: 3500, 50: 1900, 80: 200},
            "B11": {10: 1600, 50: 2600, 80: 100}, "B12": {10: 800, 50: 2300, 80: 80}}
    rng = np.random.default_rng(0)
    items = []
    for d in range(3):
        assets = {}
        for b, v in refl.items():
            a = np.vectorize(v.get)(wc) + 1000 + rng.normal(0, 40, wc.shape)
            assets[b] = SimpleNamespace(href=_tif(tmp_path / f"{b}_{d}.tif", a, "uint16"))
        assets["SCL"] = SimpleNamespace(href=_tif(tmp_path / f"scl_{d}.tif", np.full(wc.shape, 4), "uint8"))
        items.append(SimpleNamespace(id=f"s{d}", assets=assets, properties={"eo:cloud_cover": 5,
                                                                            "s2:processing_baseline": "05.10"}))
    wcov = SimpleNamespace(id="wc", assets={"map": SimpleNamespace(href=_tif(tmp_path / "wc.tif", wc, "uint8"))},
                           properties={"esa_worldcover:product_version": "2.0.0"})
    dem = SimpleNamespace(id="dem", assets={"data": SimpleNamespace(
        href=_tif(tmp_path / "dem.tif", 200 + cc * 2.0 + rr * 0.5, "float32"))}, properties={})

    class Cat:
        def search(self, collections, **kw):
            c = collections[0]
            its = items if c == "sentinel-2-l2a" else [wcov] if c == "esa-worldcover" else [dem]
            return SimpleNamespace(items=lambda: its)

    return Cat()


def _job(tmp_path, procs, years=(2021, 2025), mca=None):
    b = gpd.GeoDataFrame(geometry=[box(X0 + 20, Y0 - 580, X0 + 580, Y0 - 20)], crs=CRS).to_crs(4326)
    b.to_file(tmp_path / "job1.geojson", driver="GeoJSON")
    job = {"id": "job1", "title": "Test", "years": list(years), "processes": procs}
    if mca:
        job["mca"] = mca
    import yaml

    (tmp_path / "job1.yaml").write_text(yaml.safe_dump(job))
    return tmp_path / "job1.yaml"


def test_full_job_runs_and_writes_everything(tmp_path):
    cat = _fake(tmp_path)
    jp = _job(tmp_path, ["indices", "lulc", "accuracy", "change", "mca"],
              mca={"criteria": {"slope": {"weight": 2, "direction": "lower"},
                                "dist_water": {"weight": 1, "direction": "lower"}}, "exclude": ["Water"]})
    out = tmp_path / "out"
    s = A.run(jp, out, catalog=cat, log=lambda *a: None)
    st = json.loads((out / "status.json").read_text())
    assert st["state"] == "done"
    for name in ("ndvi_2021", "ndvi_2025", "lulc_2021", "lulc_2025", "mca_score", "ndvi_change_2021_2025"):
        assert (out / f"{name}.tif").exists() and (out / f"{name}.png").exists(), name
    a = s["numbers"]["agreement_2025"]
    assert a["overall_pct"] > 90 and set(a["classes"]) == {"Tree cover", "Built-up", "Water"}
    assert (out / "points_to_label.csv").exists() and (out / "points_to_label.kml").exists()
    assert s["numbers"]["mca_weights"] == {"slope": 0.667, "dist_water": 0.333}
    assert s["numbers"]["mca_excluded_ha"] > 0
    import importlib.util

    assert (out / "report.pdf").exists() or importlib.util.find_spec("matplotlib") is None
    assert s["numbers"]["changed_ha"] < 5           # nothing changed between the two fake years
    assert s["numbers"]["coverage_pct_2025"] == 100.0


def test_olofsson_from_student_labels():
    import pandas as pd

    key = pd.DataFrame({"point_id": ["a", "b", "c", "d"], "map_class": ["Water", "Water", "Tree cover", "Tree cover"]})
    lab = pd.DataFrame({"point_id": ["a", "b", "c", "d"], "reference_class": ["Water", "Tree cover", "Tree cover", ""]})
    oa, ci, t = A.olofsson(lab, key, {"Water": 10, "Tree cover": 30})
    assert oa == 87.5 and list(t.Points) == [2, 1]


def test_mca_needs_a_weight():
    with pytest.raises(RuntimeError):
        A.mca({"ndvi": np.ones((2, 2))}, {"ndvi": {"weight": 0}}, np.ones((2, 2), bool), np.zeros((2, 2), bool))


def test_sample_size_follows_olofsson():
    # every class expected 85% accurate, +/- 5 points at 95%: n = (0.357 / 0.02551)^2 = 196
    p = A.sample_size({1: 600, 2: 300, 3: 100}, {1: .85, 2: .85, 3: .85}, margin_pct=5)
    assert p["formula_n"] == 196
    assert all(v >= 50 for v in p["by_class"].values())
    assert p["by_class"][1] > p["by_class"][2] > p["by_class"][3]          # the rest goes by area
    assert A.sample_size({1: 600, 2: 300, 3: 100}, None, margin_pct=3)["formula_n"] > 500
    tiny = A.sample_size({1: 30, 2: 5000})                              # a class smaller than 50 pixels
    assert tiny["by_class"][1] == 30
