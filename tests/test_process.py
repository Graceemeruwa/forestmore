"""End-to-end tests of flight processing on small synthetic orthomosaics."""

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")

from rasterio.enums import ColorInterp  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from plantmore.cli import main  # noqa: E402
from plantmore.process import common_boundary, export_app_layers, process_flight  # noqa: E402

GREEN = (60, 160, 50)
BROWN = (150, 120, 90)
PX = 0.05  # 5 cm source pixels


def make_ortho(path, size=400, x0=597800.0, alpha=True, green_frac=0.5, fill=0):
    """size x size px RGB(A) image: left part green, rest brown, outer 40 px border empty."""
    h = w = size
    rgb = np.zeros((3, h, w), dtype="uint8")
    split = int(w * green_frac)
    for i in range(3):
        rgb[i, :, :split] = GREEN[i]
        rgb[i, :, split:] = BROWN[i]
    valid = np.zeros((h, w), bool)
    valid[40:-40, 40:-40] = True
    rgb[:, ~valid] = fill
    count = 4 if alpha else 3
    prof = dict(driver="GTiff", width=w, height=h, count=count, dtype="uint8",
                crs="EPSG:32631", transform=from_origin(x0, 823000.0, PX, PX))
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(rgb, [1, 2, 3])
        if alpha:
            dst.write((valid * 255).astype("uint8"), 4)
            dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
    return valid


@pytest.mark.parametrize("alpha,fill", [(True, 0), (False, 0), (False, 255)])
def test_process_flight_numbers(tmp_path, alpha, fill):
    src = tmp_path / "ortho.tif"
    valid = make_ortho(src, alpha=alpha, fill=fill)
    s = process_flight(src, tmp_path / "out", "f1", res=0.10, display_res=0.20, strip_rows=37)

    expected_ha = valid.sum() * PX * PX / 10_000
    assert s["mapped_area_ha"] == pytest.approx(expected_ha, rel=0.03)
    # left half green: green share of valid area = (200-40)/(400-80) = 0.5
    assert s["green_cover_pct"] == pytest.approx(50, abs=2)
    assert s["working_resolution_m"] == 0.1
    assert s["exg_p90"] > 0.2 and s["exg_p10"] < 0.05

    d = tmp_path / "out" / "f1"
    for name in ["greenness_exg.tif", "green_cover.tif", "rgb_display.tif", "footprint.geojson", "summary.json"]:
        assert (d / name).exists(), name

    with rasterio.open(d / "green_cover.tif") as c:
        cov = c.read(1)
        assert c.res == pytest.approx((0.1, 0.1))
        assert set(np.unique(cov)) <= {0, 1, 255}
        assert (cov[0] == 255).all()  # empty border is no data
    with rasterio.open(d / "rgb_display.tif") as r:
        assert r.driver == "GTiff" and r.count == 3
        assert r.res == pytest.approx((0.2, 0.2))
        assert r.read_masks(1)[0, 0] == 0 and r.read_masks(1)[r.height // 2, r.width // 2] == 255

    fp = gpd.read_file(d / "footprint.geojson")
    assert fp.crs.to_epsg() == 4326
    assert fp.to_crs(32631).area.sum() / 10_000 == pytest.approx(expected_ha, rel=0.1)


def test_never_upsamples(tmp_path):
    src = tmp_path / "ortho.tif"
    make_ortho(src)
    s = process_flight(src, tmp_path / "out", "f", res=0.01, display_res=0.01)
    assert s["working_resolution_m"] == pytest.approx(PX)


def test_rejects_unprojected(tmp_path):
    p = tmp_path / "geo.tif"
    with rasterio.open(p, "w", driver="GTiff", width=10, height=10, count=3, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(3.8, 7.4, 1e-5, 1e-5)) as d:
        d.write(np.zeros((3, 10, 10), "uint8"))
    with pytest.raises(ValueError, match="projected"):
        process_flight(p, tmp_path / "out", "f")


def test_app_layers(tmp_path):
    src = tmp_path / "ortho.tif"
    make_ortho(src)
    process_flight(src, tmp_path / "out", "f", res=0.10, display_res=0.20)
    shapes = export_app_layers(tmp_path / "out" / "f", res=0.5)
    with rasterio.open(tmp_path / "out" / "f" / "green_cover_app.tif") as c:
        frac = c.read(1)
        assert c.res == pytest.approx((0.5, 0.5))
        assert frac.shape == shapes["green_cover_app.tif"]
        inner = frac[frac != 255]
        assert inner.min() >= 0 and inner.max() == 100
        assert (inner == 0).any()


def test_common_boundary_and_cli(tmp_path, capsys):
    a, b = tmp_path / "a.tif", tmp_path / "b.tif"
    make_ortho(a, x0=597800.0)
    make_ortho(b, x0=597805.0)  # shifted 5 m east
    out = tmp_path / "res"
    main(["process", str(a), "--name", "2022-01", "--out", str(out), "--display-res", "0.2"])
    main(["process", str(b), "--name", "2022-02", "--out", str(out), "--display-res", "0.2"])
    capsys.readouterr()
    main(["boundary", str(out), "--out", str(out / "site_boundary.geojson")])
    res = json.loads(capsys.readouterr().out)
    # each covers 16 x 16 m; overlap is 11 x 16 m
    assert res["flights"] == 2
    assert res["common_area_ha"] == pytest.approx(11 * 16 / 10_000, rel=0.1)
    assert (out / "2022-01" / "green_cover_app.tif").exists()


def test_reproject_latlon_ortho(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    from plantmore.process import process_flight, to_projected, utm_crs

    assert utm_crs(3.89, 7.44) == "EPSG:32631"
    src = tmp_path / "ll.tif"
    d = 0.03 / 111_320            # about 3 cm in degrees
    rng = np.random.default_rng(0)
    a = rng.integers(40, 200, (3, 400, 400)).astype("uint8")
    a[1, :200] = 220               # green top half
    with rasterio.open(src, "w", driver="GTiff", width=400, height=400, count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(3.89, 7.44, d, d)) as f:
        f.write(a)
    out = tmp_path / "utm.tif"
    assert to_projected(src, out) == "EPSG:32631"
    with rasterio.open(out) as f:
        assert f.crs.to_epsg() == 32631 and f.count == 4
        assert abs(f.res[0] - 0.0298) < 0.002
        assert f.read(4).mean() > 200          # mostly valid
    assert to_projected(out, tmp_path / "x.tif") is None
    s = process_flight(out, tmp_path / "res", "2026-12", res=0.10)
    assert s["crs"] == "EPSG:32631" and 1 < s["mapped_area_ha"] * 10_000 < 160
