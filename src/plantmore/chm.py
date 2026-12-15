"""Canopy height from the Meta / WRI 1 m global canopy height map (CHMv2).

Source: s3://dataforgood-fb-data/forests/v2/global/dinov3_global_chm_v2_ml3/ (open, CC BY 4.0),
tiles named by zoom-10 quadkey, EPSG:3857, ~1.19 m pixels, canopy height in whole metres (uint8).
Each tile has a metadata GeoJSON with the acquisition date of the source imagery.

For Awba Dam the imagery is from 3 January 2020, so the layer shows the site before the
2022 replanting: heights of the trees already there, not the new seedlings.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

BUCKET = "https://dataforgood-fb-data.s3.amazonaws.com/"
V2 = "forests/v2/global/dinov3_global_chm_v2_ml3"
CITATION = ("Meta and World Resources Institute (2026). Version 2 High Resolution Canopy Height Maps (CHMv2), "
            "https://registry.opendata.aws/dataforgood-fb-forestsv2/. Source imagery (c) Vantor.")


def quadkey(lon: float, lat: float, zoom: int) -> str:
    """Bing / Web-Mercator quadkey of the tile containing (lon, lat)."""
    s = math.sin(math.radians(lat))
    x = (lon + 180) / 360
    y = 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)
    n = 2 ** zoom
    tx, ty = min(n - 1, int(x * n)), min(n - 1, int(y * n))
    out = ""
    for i in range(zoom, 0, -1):
        m = 1 << (i - 1)
        out += str((1 if tx & m else 0) + (2 if ty & m else 0))
    return out


def tiles_for(boundary, zoom: int = 10) -> list[str]:
    minx, miny, maxx, maxy = boundary.to_crs(4326).total_bounds
    return sorted({quadkey(x, y, zoom) for x in (minx, maxx) for y in (miny, maxy)})


def read_chm(boundary, url_for=lambda qk: f"/vsicurl/{BUCKET}{V2}/chm/{qk}.tif", res: float = 1.0,
             crs: str | None = None):
    """Canopy height (m, float32, NaN outside) on a 1 m UTM grid over the boundary, plus the grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    crs = crs or boundary.estimate_utm_crs().to_string()
    b = boundary.to_crs(crs)
    minx, miny, maxx, maxy = b.total_bounds
    minx, miny = math.floor(minx / res) * res, math.floor(miny / res) * res
    maxx, maxy = math.ceil(maxx / res) * res, math.ceil(maxy / res) * res
    w, h = int(round((maxx - minx) / res)), int(round((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)
    out = np.full((h, w), np.nan, "float32")
    for qk in tiles_for(boundary):
        with rasterio.open(url_for(qk)) as src, WarpedVRT(src, crs=crs, transform=transform, width=w, height=h,
                                                           resampling=Resampling.bilinear, nodata=255) as vrt:
            a = vrt.read(1, masked=True)
        take = ~np.ma.getmaskarray(a) & np.isnan(out)
        out[take] = a.data[take]
    from rasterio.features import geometry_mask

    inside = geometry_mask(list(b.geometry), out_shape=(h, w), transform=transform, invert=True)
    out[~inside] = np.nan
    return out, transform, crs


def acquisition_dates(boundary, meta_for=lambda qk: f"{BUCKET}{V2}/metadata/{qk}.geojson") -> list[str]:
    """Imagery dates of the metadata polygons that touch the boundary."""
    import geopandas as gpd

    site = boundary.to_crs(4326).union_all()
    dates = set()
    for qk in tiles_for(boundary):
        g = gpd.read_file(meta_for(qk))
        if g.crs is None:
            g = g.set_crs(4326)
        hit = g[g.to_crs(4326).intersects(site)]
        dates |= {str(d)[:10] for d in hit["acq_date"]}
    return sorted(dates)


def tree_tops(chm: np.ndarray, transform, min_height: float = 5.0, min_distance_m: float = 3.0, res: float = 1.0):
    """Local maxima of the canopy height model = tops of individual tall trees.

    Smoothed with a 1-pixel Gaussian first to suppress single-pixel noise. Returns (x, y, height) rows.
    """
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max

    a = np.nan_to_num(chm, nan=0.0)
    sm = ndi.gaussian_filter(a, 1.0)
    pk = peak_local_max(sm, min_distance=max(1, int(round(min_distance_m / res))), threshold_abs=min_height,
                        exclude_border=False)
    if len(pk) == 0:
        return np.zeros((0, 3))
    xs = transform.c + (pk[:, 1] + 0.5) * transform.a
    ys = transform.f + (pk[:, 0] + 0.5) * transform.e
    return np.column_stack([xs, ys, a[pk[:, 0], pk[:, 1]]])


def summary(chm: np.ndarray, res: float = 1.0) -> dict:
    ok = np.isfinite(chm)
    n = ok.sum()
    ha = res * res / 10_000
    return {
        "mapped_ha": round(float(n * ha), 2),
        "canopy_2m_pct": round(float(100 * (chm[ok] >= 2).sum() / n), 1) if n else None,
        "canopy_5m_pct": round(float(100 * (chm[ok] >= 5).sum() / n), 1) if n else None,
        "mean_height_m_where_2m": round(float(np.mean(chm[ok][chm[ok] >= 2])), 1) if n and (chm[ok] >= 2).any() else None,
        "max_height_m": round(float(np.max(chm[ok])), 1) if n else None,
    }


def build(results_dir, boundary=None, redo: bool = False, log=print, **kw) -> bool:
    """Write meta_chm.tif, meta_treetops.csv and meta_chm.json into a site's results folder."""
    import geopandas as gpd
    import pandas as pd
    import rasterio
    from pyproj import Transformer

    rdir = Path(results_dir)
    if (rdir / "meta_chm.tif").exists() and not redo:
        return False
    boundary = boundary if boundary is not None else gpd.read_file(rdir / "site_boundary.geojson")
    chm, transform, crs = read_chm(boundary, **{k: v for k, v in kw.items() if k == "url_for"})
    with rasterio.open(rdir / "meta_chm.tif", "w", driver="GTiff", width=chm.shape[1], height=chm.shape[0], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=float("nan"), compress="deflate") as d:
        d.write(chm, 1)
        d.set_band_description(1, "canopy height (m), Meta/WRI CHMv2")
    tops = tree_tops(chm, transform)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(tops[:, 0], tops[:, 1])
    pd.DataFrame({"x": np.round(tops[:, 0], 2), "y": np.round(tops[:, 1], 2), "lon": np.round(lon, 7),
                  "lat": np.round(lat, 7), "height_m": np.round(tops[:, 2], 1)}).to_csv(rdir / "meta_treetops.csv",
                                                                                     index=False)
    dates = acquisition_dates(boundary, **{k: v for k, v in kw.items() if k == "meta_for"})
    info = {"source": CITATION, "imagery_dates": dates, "tree_tops_5m": int(len(tops)), **summary(chm)}
    (rdir / "meta_chm.json").write_text(json.dumps(info, indent=2))
    log(f"{rdir.name}: canopy height written, imagery {dates}, {len(tops)} tree tops >= 5 m")
    return True
