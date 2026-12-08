"""Load and check an uploaded site boundary (plug and play entry point).

Accepts: zipped shapefile (.zip), .shp, .kml, .kmz, .geojson, .gpkg.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

SUPPORTED = {".zip", ".shp", ".kml", ".kmz", ".geojson", ".json", ".gpkg"}


def load_boundary(path: str | Path, target_crs: str = "EPSG:32631"):
    """Read a boundary file, fix geometry, dissolve to one area, reproject.

    Returns a GeoDataFrame with one row and an `area_ha` column.
    """
    import geopandas as gpd

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported boundary file {suffix}; use one of {sorted(SUPPORTED)}")

    if suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            shps = [n for n in z.namelist() if n.lower().endswith(".shp")]
        if not shps:
            raise ValueError("zip has no .shp file")
        gdf = gpd.read_file(f"zip://{path}!{shps[0]}")
    elif suffix == ".kmz":
        gdf = gpd.read_file(f"zip://{path}!doc.kml", driver="KML")
    else:
        gdf = gpd.read_file(path)

    if gdf.crs is None:
        raise ValueError("boundary has no coordinate system (.prj missing?)")
    gdf = gdf[gdf.geometry.notna()]
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
    if gdf.empty:
        raise ValueError("boundary has no polygons")

    gdf = gdf.to_crs(target_crs)
    gdf["geometry"] = gdf.geometry.make_valid()
    site = gdf.dissolve().reset_index(drop=True)[["geometry"]]
    site["area_ha"] = site.geometry.area / 10_000
    return site


def check_overlap(site, raster_bounds, raster_crs) -> float:
    """Share of the site (0-1) covered by a flight's footprint."""
    import geopandas as gpd
    from shapely.geometry import box

    fp = gpd.GeoSeries([box(*raster_bounds)], crs=raster_crs).to_crs(site.crs)
    covered = site.geometry.iloc[0].intersection(fp.iloc[0]).area
    return covered / site.geometry.iloc[0].area
