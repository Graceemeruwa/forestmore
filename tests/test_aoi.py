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
    with pytest.raises(ValueError, match="no polygons"):
        load_boundary(p)
    q = tmp_path / "x.csv"
    q.write_text("a,b")
    with pytest.raises(ValueError, match="unsupported"):
        load_boundary(q)


def test_zip_without_shp(tmp_path):
    z = tmp_path / "empty.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("readme.txt", "x")
    with pytest.raises(ValueError, match="no .shp"):
        load_boundary(z)


def test_overlap():
    b = load_boundary_from(gdf())
    minx, miny, maxx, maxy = b.total_bounds
    assert check_overlap(b, (minx, miny, maxx, maxy), "EPSG:32631") == pytest.approx(1.0)
    half = (minx, miny, (minx + maxx) / 2, maxy)
    assert check_overlap(b, half, "EPSG:32631") == pytest.approx(0.5, rel=0.01)


def load_boundary_from(g):
    return g.to_crs(32631)
