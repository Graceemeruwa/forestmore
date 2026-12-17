"""Boundary upload: GeoJSON, zipped shapefile, KML, and bad inputs."""

import zipfile

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import Point, box  # noqa: E402

from plantmore.aoi import check_overlap, load_boundary  # noqa: E402

SITE = box(3.8862, 7.4380, 3.8890, 7.4410)  # small area near Awba Dam, lon/lat


def gdf():
    return gpd.GeoDataFrame({"name": ["a"]}, geometry=[SITE], crs="EPSG:4326")


def test_geojson(tmp_path):
    p = tmp_path / "b.geojson"
    gdf().to_file(p, driver="GeoJSON")
    b = load_boundary(p)
    assert b.crs.to_epsg() == 32631 and len(b) == 1
    assert 8 < b["area_ha"].iloc[0] < 12


def test_zipped_shapefile(tmp_path):
    shp_dir = tmp_path / "shp"
    shp_dir.mkdir()
    gdf().to_file(shp_dir / "site.shp")
    z = tmp_path / "site.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in shp_dir.iterdir():
            zf.write(f, f.name)
    b = load_boundary(z)
    assert 8 < b["area_ha"].iloc[0] < 12


def test_kml(tmp_path):
    p = tmp_path / "b.kml"
    gdf().to_file(p, driver="KML")
    assert 8 < load_boundary(p)["area_ha"].iloc[0] < 12


def test_multiple_polygons_dissolved(tmp_path):
    p = tmp_path / "two.geojson"
    g = gpd.GeoDataFrame(geometry=[box(3.886, 7.438, 3.887, 7.439), box(3.888, 7.438, 3.889, 7.439)], crs=4326)
    g.to_file(p, driver="GeoJSON")
    assert len(load_boundary(p)) == 1


def test_rejects_points_and_bad_types(tmp_path):
    p = tmp_path / "pts.geojson"
    gpd.GeoDataFrame(geometry=[Point(3.887, 7.439)], crs=4326).to_file(p, driver="GeoJSON")
    with pytest.raises(ValueError, match="no area found"):
        load_boundary(p)
    q = tmp_path / "x.csv"
    q.write_text("a,b")
    with pytest.raises(ValueError, match="unsupported"):
        load_boundary(q)


def test_zip_without_shp(tmp_path):
    z = tmp_path / "empty.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("readme.txt", "x")
    with pytest.raises(ValueError, match="no shapefile"):
        load_boundary(z)


def test_overlap():
    b = load_boundary_from(gdf())
    minx, miny, maxx, maxy = b.total_bounds
    assert check_overlap(b, (minx, miny, maxx, maxy), "EPSG:32631") == pytest.approx(1.0)
    half = (minx, miny, (minx + maxx) / 2, maxy)
    assert check_overlap(b, half, "EPSG:32631") == pytest.approx(0.5, rel=0.01)


def load_boundary_from(g):
    return g.to_crs(32631)


def test_outline_drawn_as_lines_and_multi_layer_zip(tmp_path):
    import zipfile

    import geopandas as gpd
    from shapely.geometry import LineString, Point

    from plantmore.aoi import load_boundary

    ring = [(3.890, 7.440), (3.894, 7.440), (3.894, 7.444), (3.890, 7.444), (3.890, 7.440)]
    d = tmp_path / "shp"
    d.mkdir()
    gpd.GeoDataFrame(geometry=[Point(3.891, 7.441)], crs=4326).to_file(d / "a_points.shp")   # read first, no area
    gpd.GeoDataFrame(geometry=[LineString(ring)], crs=4326).to_file(d / "b_outline.shp")    # outline as a line
    z = tmp_path / "site.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in d.iterdir():
            zf.write(f, f"folder/{f.name}")
    site = load_boundary(z)
    assert 18 < site["area_ha"].iloc[0] < 22          # about 440 m x 440 m
    open_line = LineString(ring[:-1])                    # ends do not meet
    gpd.GeoDataFrame(geometry=[open_line], crs=4326).to_file(tmp_path / "open.geojson", driver="GeoJSON")
    assert load_boundary(tmp_path / "open.geojson")["area_ha"].iloc[0] > 18
