"""Site analysis tests on synthetic grids and synthetic processed flights."""

import json

import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from plantmore import site as S  # noqa: E402

X0, Y0 = 597800.0, 823000.0


def boundary(w=100, h=60):
    return gpd.GeoDataFrame(geometry=[box(X0, Y0 - h, X0 + w, Y0)], crs="EPSG:32631")


def test_season():
    assert S.season("2022-02") == "dry" and S.season("2022-11") == "dry"
    assert S.season("2022-05") == "wet" and S.season("2026-08") == "wet"


def test_grid_and_rasterize():
    g = S.make_grid(boundary(), res=0.5)
    assert g.shape == (120, 200)
    inside = S.rasterize_boundary(boundary(), g)
    assert inside.all()
    assert g.cell_ha == pytest.approx(0.25 / 10_000)


def test_row_labels():
    assert [S._row_label(i) for i in (0, 1, 25, 26, 27)] == ["A", "B", "Z", "AA", "AB"]


def test_grid_zones_cover_site():
    z = S.grid_zones(boundary(250, 150), size_m=100)
    assert list(z["zone"][:3]) == ["A1", "A2", "A3"]
    assert z.area.sum() == pytest.approx(250 * 150)
    assert len(z) == 6  # 3 columns x 2 rows of 100 m blocks


def test_water_from_rgb_finds_grey_pond_not_brown_ground():
    h, w = 200, 200
    rgb = np.zeros((3, h, w), "float32")
    rgb[0], rgb[1], rgb[2] = 150, 120, 90           # brown ground
    rgb[:, 50:150, 50:150] = 110                     # grey smooth pond 50 x 50 m at 0.5 m
    rgb[:, 0:20, 0:20] = 110                         # small grey patch 100 m2 -> dropped
    noise = np.random.default_rng(0).normal(0, 2, (h, w)).astype("float32")
    rgb[:, 50:150, 50:150] += noise[50:150, 50:150]
    water = S.water_from_rgb(rgb, res=0.5)
    assert water[60:140, 60:140].all()
    assert not water[:20, :20].any()
    assert water.sum() * 0.25 == pytest.approx(2500, rel=0.05)


def test_combine_water_majority():
    a = np.zeros((10, 10), bool); a[:5] = True
    b = np.zeros((10, 10), bool); b[:5] = True; b[8:] = True   # extra false patch in one flight
    c = np.zeros((10, 10), bool); c[:5] = True
    cov = [np.ones((10, 10), bool)] * 3
    out = S.combine_water([a, b, c], cov, min_area_m2=0, res=1)
    assert out[:5].all() and not out[5:].any()


def test_change_codes():
    a = np.array([10, 10, 80, 80, np.nan])
    b = np.array([10, 80, 10, 80, 50])
    assert S.change_map(a, b).tolist() == [0, 1, 2, 3, 255]


def test_plantable_excludes_green_water_buffer_and_specks():
    res = 1.0
    cover = np.zeros((100, 100), "float32")
    cover[:, 80:] = 90                      # green strip
    cover[0:2, 0:2] = np.nan                # no data
    water = np.zeros((100, 100), bool); water[:, :20] = True
    inside = np.ones((100, 100), bool)
    p = S.plantable_area(cover, water, inside, res, water_buffer_m=10, min_patch_m2=50)
    assert not p[:, :30].any()              # water (cols 0-19) + 10 m buffer (cols 20-29)
    assert not p[:, 80:].any()              # green
    assert p[2:, 30:80].all()
    assert p.sum() == 100 * 50


def test_zone_table_counts():
    g = S.Grid(from_origin(X0, Y0, 1.0, 1.0), (60, 100), "EPSG:32631", 1.0)
    z = S.grid_zones(boundary(100, 60), size_m=50)          # 2 x 2 blocks: A1 A2 / B1 B2
    zid = S.zone_raster(z, g)
    cover = np.full(g.shape, 40.0)
    water = np.zeros(g.shape, bool); water[:10, :50] = True  # 500 m2 water in A1
    plant = np.zeros(g.shape, bool); plant[30:60, 50:100] = True  # B2 rows 50-59 -> 10 x 50 = 500 m2 in B2
    trees = [(X0 + 75, Y0 - 55), (X0 + 76, Y0 - 56), (X0 + 10, Y0 - 5)]
    t = S.zone_table(z, zid, g, cover, water, plant, per_ha=1111, allowance=0.0, trees_xy=trees).set_index("zone")
    assert t.loc["A1", "water_ha"] == pytest.approx(0.05)
    assert t.loc["A1", "area_ha"] == pytest.approx(0.25)
    assert t.loc["B2", "area_ha"] == pytest.approx(0.05)
    assert t.loc["B2", "plantable_ha"] == pytest.approx(0.05)
    assert t.loc["B2", "seedlings"] == int(np.ceil(0.05 * 1111))
    assert t.loc["B2", "trees"] == 2 and t.loc["A1", "trees"] == 1
    assert t.loc["A2", "green_cover_pct"] == pytest.approx(40)


def _write(path, arr, transform, dtype, nodata=None, count=1, mask=None):
    prof = dict(driver="GTiff", width=arr.shape[-1], height=arr.shape[-2], count=count, dtype=dtype,
                crs="EPSG:32631", transform=transform, nodata=nodata)
    with rasterio.open(path, "w", **prof) as d:
        d.write(arr if count > 1 else arr[None])
        if mask is not None:
            d.write_mask(mask)


def make_flight(root, name, green_pct):
    d = root / name
    d.mkdir(parents=True)
    t = from_origin(X0 - 10, Y0 + 10, 0.5, 0.5)                 # flight extends 10 m beyond site
    h, w = 160, 240
    cov = np.full((h, w), green_pct, "uint8")
    _write(d / "green_cover_app.tif", cov, t, "uint8", 255)
    _write(d / "greenness_exg_app.tif", np.full((h, w), 100, "int16"), t, "int16", -32768)
    rgb = np.zeros((3, h, w), "uint8"); rgb[0], rgb[1], rgb[2] = 150, 120, 90
    rgb[:, 30:110, 40:180] = 110                                  # pond 40 x 70 m, inside the site
    _write(d / "rgb_display.tif", rgb, t, "uint8", count=3, mask=np.full((h, w), 255, "uint8"))
    (d / "summary.json").write_text(json.dumps({"flight": name}))


def test_load_site_end_to_end(tmp_path):
    make_flight(tmp_path, "2022-02", 20)
    make_flight(tmp_path, "2022-05", 90)
    boundary(100, 60).to_file(tmp_path / "site_boundary.geojson")
    st = S.load_site(tmp_path)
    assert st.flights == ["2022-02", "2022-05"]
    assert st.grid.shape == (120, 200)
    s = S.site_summary(st, "2022-02")
    assert s["boundary_ha"] == pytest.approx(0.6)
    # pond: 40 x 70 m = 0.28 ha, fully inside the site
    assert s["water_ha"] == pytest.approx(0.28, rel=0.05)
    assert s["green_cover_pct_of_land"] == pytest.approx(20)
    assert S.site_summary(st, "2022-05")["green_cover_pct_of_land"] == pytest.approx(90)
    assert S.pick_dry_flight(st.flights) == ("2022-02", True)
    assert S.pick_dry_flight(["2022-05"]) == ("2022-05", False)
    json.dumps(s)  # plain types only


def test_near_points_radius():
    g = S.Grid(from_origin(X0, Y0, 0.5, 0.5), (40, 40), "EPSG:32631", 0.5)
    m = S.near_points([(X0 + 10.25, Y0 - 10.25)], g, 1.5)
    assert m[20, 20] and m[20, 23] and not m[20, 24]   # 3 cells = 1.5 m
    assert not S.near_points([], g, 1.5).any()
    assert not S.near_points([(0, 0)], g, 1.5).any()    # outside grid


def test_combine_plants_drops_young_inside_big_crowns():
    trees = [(0.0, 0.0)]
    keep = S.combine_plants(trees, [2.0], [(0.5, 0.5), (1.9, 0.0), (5.0, 5.0)])
    assert keep.tolist() == [False, False, True]
    assert S.combine_plants([], [], [(1.0, 1.0)]).tolist() == [True]
    assert S.combine_plants(trees, [0.2], [(0.9, 0.0)]).tolist() == [False]  # min separation 1 m


def test_plantable_exclude_mask():
    cover = np.zeros((20, 20), "float32")
    inside = np.ones((20, 20), bool)
    water = np.zeros((20, 20), bool)
    ex = np.zeros((20, 20), bool); ex[:, :10] = True
    p = S.plantable_area(cover, water, inside, 1.0, water_buffer_m=0, min_patch_m2=0, exclude=ex)
    assert not p[:, :10].any() and p[:, 10:].all()


def test_disks_paint_codes_and_clip_at_edges():
    g = S.Grid(from_origin(X0, Y0, 0.5, 0.5), (20, 20), "EPSG:32631", 0.5)
    m = S.disks([(X0 + 5.25, Y0 - 5.25)], 1.0, g)                 # centre cell (10, 10), radius 2 cells
    assert m[10, 10] == 1 and m[10, 12] == 1 and m[10, 13] == 0 and m.sum() == 13
    m = S.disks([(X0 + 0.25, Y0 - 0.25)], [1.0], g, out=m, code=2)  # corner, clipped
    assert m[0, 0] == 2 and m[10, 10] == 1
    assert S.disks([], 1.0, g).sum() == 0


def test_select_flights():
    fl = ["2022-02", "2022-05", "2022-11", "2026-12"]
    assert S.select_flights(fl, None) == fl
    assert S.select_flights(fl, ["2022-11", "2026-12"]) == ["2022-11", "2026-12"]
    assert S.select_flights(fl, ["2022-11", "2026-12", "2030-01"]) == ["2022-11", "2026-12"]
    assert S.select_flights(fl, ["1999-01"]) == fl   # nothing matches: show everything rather than nothing


def test_vegetation_change_smooths_and_finds_regrowth():
    import numpy as np

    from plantmore import site as S

    land = np.ones((60, 60), bool)
    a = np.zeros((60, 60), "float32")
    b = np.zeros((60, 60), "float32")
    a[:, :20] = 80; b[:, :20] = 82          # vegetated both, about the same
    a[:, 20:40] = 20; b[:, 20:40] = 90      # sparse -> dense: became vegetated
    a[:, 40:] = 55; b[:, 40:] = 95          # vegetated both, much denser
    rng = np.random.default_rng(1)
    a[rng.random(a.shape) < 0.05] = 100     # speckle: isolated green cells must not flip classes
    out = S.vegetation_change(a, b, land, 0.5)
    mid = out[:, 25:35]
    assert (mid == S.BECAME_VEG).mean() > 0.95
    assert (out[:, 5:15] == S.STABLE_VEG).mean() > 0.95
    assert (out[:, 45:55] == S.DENSER).mean() > 0.95
    assert S.vegetated(b, land, 0.5).mean() > 0.95


def test_pathways_are_not_plantable():
    import numpy as np

    from plantmore import site as S

    res = 0.5
    cover = np.full((300, 300), 80.0)            # green everywhere
    cover[20:180, 100:108] = 5                   # a 4 m wide, 80 m long open strip: a path
    cover[200:260, 150:220] = 5                  # a 30 x 35 m open patch: plantable
    inside = np.ones_like(cover, bool)
    water = np.zeros_like(inside)
    p = S.plantable_area(cover, water, inside, res)
    assert not p[100, 104] and p[230, 180]
    assert S.pathways(S.plantable_area(cover, water, inside, res, drop_paths=False), res)[100, 104]


def test_site_change_uses_random_forest_maps_when_present():
    g = S.Grid(from_origin(0, 2, 1, 1), (2, 2), "EPSG:32631", 1.0)
    site = S.Site(g, np.ones((2, 2), bool), ["a", "b"], {"a": np.full((2, 2), 80.0), "b": np.full((2, 2), 80.0)},
                  {}, {}, np.zeros((2, 2), bool), {},
                  rf={"a": np.array([[1, 0], [1, 255]], "uint8"), "b": np.array([[1, 1], [0, 0]], "uint8")})
    land = np.ones((2, 2), bool)
    c = S.site_change(site, "a", "b", land)
    assert c[0, 0] == S.STABLE_VEG and c[0, 1] == S.BECAME_VEG and c[1, 0] == S.LOST_VEG and c[1, 1] == S.NODATA
    assert S.vegetation_mask(site, "b", land).sum() == 2
