"""Load and check an uploaded site boundary (plug and play entry point).

Accepts: zipped shapefile (.zip), .shp, .kml, .kmz, .geojson, .gpkg.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

SUPPORTED = {".zip", ".shp", ".kml", ".kmz", ".geojson", ".json", ".gpkg"}


def _polygons_from(gdf):
    """Polygons in a layer: polygons as they are, polygons inside geometry collections, and closed outlines drawn
    as lines (a common way to draw a site boundary), turned into areas."""
    import geopandas as gpd
    from shapely.geometry import LineString, MultiLineString, Polygon
    from shapely.ops import polygonize, unary_union

    out = []
    lines = []
    for geom in gdf.geometry.explode(index_parts=False):
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type in ("Polygon", "MultiPolygon"):
            out.append(geom)
        elif geom.geom_type == "GeometryCollection":
            out += [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
            lines += [g for g in geom.geoms if g.geom_type in ("LineString", "LinearRing")]
        elif geom.geom_type in ("LineString", "LinearRing"):
            lines.append(geom)
    if lines and not out:
        merged = unary_union(lines)
        out = list(polygonize(merged))
        if not out:   # an outline whose ends almost meet: close it
            parts = merged.geoms if isinstance(merged, MultiLineString) else [merged]
            for ln in parts:
                c = list(ln.coords)
                if len(c) >= 3:
                    out.append(Polygon(c + [c[0]]))
    out = [g.buffer(0) if not g.is_valid else g for g in out]
    out = [g for g in out if not g.is_empty and g.area > 0]
    return gpd.GeoDataFrame(geometry=out, crs=gdf.crs)


def load_boundary(path: str | Path, target_crs: str | None = None):
    """Read a boundary file, fix geometry, dissolve to one area, reproject to the site's UTM zone.

    Accepts polygons, or a closed outline drawn as lines. In a zipped shapefile or a KML/KMZ every layer is read.
    Returns a GeoDataFrame with one row and an `area_ha` column.
    """
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"unsupported boundary file {suffix}; use one of {sorted(SUPPORTED)}")

    sources = []
    if suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            shps = [n for n in z.namelist() if n.lower().endswith(".shp") and not n.startswith("__MACOSX")]
            kmls = [n for n in z.namelist() if n.lower().endswith((".kml", ".geojson", ".gpkg"))]
        if not shps and not kmls:
            raise ValueError("the zip has no shapefile (.shp with its .shx, .dbf and .prj)")
        sources = [f"zip://{path}!{n}" for n in shps + kmls]
    elif suffix == ".kmz":
        with zipfile.ZipFile(path) as z:
            kml = [n for n in z.namelist() if n.lower().endswith(".kml")]
        sources = [f"zip://{path}!{kml[0] if kml else 'doc.kml'}"]
    else:
        sources = [str(path)]

    layers, crs_missing, n_shapes = [], False, 0
    for src in sources:
        try:
            names = [r[0] for r in pyogrio.list_layers(src)]
        except Exception:
            names = [None]
        for lyr in names:
            g = gpd.read_file(src, layer=lyr) if lyr is not None else gpd.read_file(src)
            n_shapes += int(g.geometry.notna().sum())
            if g.empty:
                continue
            if g.crs is None:
                if suffix in (".kml", ".kmz"):
                    g = g.set_crs(4326)
                else:
                    crs_missing = True
                    continue
            g = _polygons_from(g)
            if not g.empty:
                layers.append(g.to_crs(4326))
    if not layers:
        if n_shapes == 0:
            raise ValueError("the file has no shapes in it (0 features): export it again with the site's polygon "
                             "selected or included")
        if crs_missing:
            raise ValueError("boundary has no coordinate system: include the .prj file in the zip")
        raise ValueError("no area found in the file: it needs a polygon, or a closed outline of the site")
    gdf = gpd.GeoDataFrame(pd.concat(layers, ignore_index=True), crs=4326)
    target_crs = target_crs or gdf.estimate_utm_crs().to_string()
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
