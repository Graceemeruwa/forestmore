"""Elevation model from the drone survey (DEM / DSM / DTM GeoTIFF).

A drone survey's elevation model is either a surface model (DSM: top of trees, buildings and
ground) or a terrain model (DTM: bare ground). Only a surface model carries tree height.
`inspect` puts the file on the site's 0.5 m grid and measures how much it stands above a
local ground estimate where the drone image is green and where it is open, which tells the two
kinds apart: in a surface model, green cells stand metres above the ground estimate; in a
terrain model they do not.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GROUND_WINDOW_M = 20.0   # window of the morphological opening used as a ground estimate


def native_info(path) -> dict:
    import rasterio

    with rasterio.open(path) as s:
        a = s.read(1, masked=True, out_shape=(max(1, s.height // 8), max(1, s.width // 8)))
        v = a.compressed()
        return {"crs": str(s.crs), "res_m_or_deg": [abs(s.res[0]), abs(s.res[1])], "size": [s.width, s.height],
                "dtype": s.dtypes[0], "nodata": s.nodata, "bands": s.count,
                "value_p1_p50_p99": [round(float(np.percentile(v, q)), 2) for q in (1, 50, 99)] if v.size else None}


def ground_estimate(elev: np.ndarray, res: float, window_m: float = GROUND_WINDOW_M) -> np.ndarray:
    """Morphological opening (minimum then maximum filter) with a window wider than a tree crown."""
    from scipy import ndimage as ndi

    k = max(3, int(round(window_m / res)) | 1)
    filled = np.where(np.isfinite(elev), elev, np.nanmax(elev) if np.isfinite(elev).any() else 0)
    return ndi.maximum_filter(ndi.minimum_filter(filled, size=k), size=k)


def inspect(dem_path, results_dir, flight: str | None = None, log=print) -> dict:
    """Put the elevation model on the site grid, describe it and write elevation/ outputs."""
    import rasterio

    from . import site as S

    rdir = Path(results_dir)
    site = S.load_site(rdir)
    g = site.grid
    out = rdir / "elevation"
    out.mkdir(exist_ok=True)
    info = {"source_file": Path(dem_path).name, "native": native_info(dem_path)}

    elev = S.read_on_grid(dem_path, g, resampling="bilinear").astype("float32")
    if elev.ndim == 3:
        elev = elev[0]
    nod = info["native"]["nodata"]
    if nod is not None:
        elev[elev == nod] = np.nan
    elev[(elev < -500) | (elev > 9000)] = np.nan
    elev[~site.inside] = np.nan
    ok = np.isfinite(elev)
    info["covered_ha"] = round(float(ok.sum() * g.cell_ha), 2)
    info["covered_share_of_site"] = round(float(ok.sum() / max(1, site.inside.sum())), 3)
    if not ok.any():
        info["kind"] = "no overlap with the site"
        (out / "elevation_info.json").write_text(json.dumps(info, indent=2))
        log(json.dumps(info))
        return info

    ground = ground_estimate(elev, g.res)
    above = np.where(ok, elev - ground, np.nan)
    flight = flight or sorted(site.cover)[-1]
    cov = site.cover[flight]
    land = ok & ~site.water
    green = land & (cov >= 50)
    open_ = land & (cov < 30)

    def pct(m):
        v = above[m]
        return [round(float(np.percentile(v, q)), 2) for q in (50, 90, 99)] if v.size else None

    info.update({
        "flight_for_cover": flight,
        "elevation_p1_p50_p99_m": [round(float(np.nanpercentile(elev, q)), 2) for q in (1, 50, 99)],
        "above_ground_estimate_green_p50_p90_p99_m": pct(green),
        "above_ground_estimate_open_p50_p90_p99_m": pct(open_),
        "water_elevation_std_m": round(float(np.nanstd(elev[ok & site.water])), 2) if (ok & site.water).any() else None,
    })
    gp = info["above_ground_estimate_green_p50_p90_p99_m"]
    op = info["above_ground_estimate_open_p50_p90_p99_m"]
    if gp and op:
        # surface model: green ground stands clearly above the ground estimate, open ground does not
        surface = gp[1] >= 3.0 and (gp[0] - op[0] >= 1.0 or gp[1] - op[1] >= 1.5)
        info["kind"] = "surface model (DSM): tops of trees" if surface else "terrain model (DTM): bare ground"
    with rasterio.open(out / "elevation_05m.tif", "w", driver="GTiff", width=g.shape[1], height=g.shape[0], count=1,
                       dtype="float32", crs=g.crs, transform=g.transform, nodata=float("nan"),
                       compress="deflate", predictor=3) as d:
        d.write(elev, 1)
    _preview(elev, above, g.res, out / "elevation_preview.png")
    (out / "elevation_info.json").write_text(json.dumps(info, indent=2))
    log(json.dumps(info, indent=2))
    return info


def _preview(elev, above, res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gy, gx = np.gradient(np.nan_to_num(elev, nan=np.nanmedian(elev)), res)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    shade = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    shade[~np.isfinite(elev)] = np.nan
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), dpi=110)
    ax[0].imshow(shade, cmap="gray")
    ax[0].set_title("Elevation model, shaded relief")
    im = ax[1].imshow(above, cmap="YlGn", vmin=0, vmax=15)
    ax[1].set_title(f"Height above local ground estimate ({GROUND_WINDOW_M:.0f} m window)")
    fig.colorbar(im, ax=ax[1], shrink=0.7, label="m")
    for a in ax:
        a.set_axis_off()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- canopy height and tree tops

GROUND_BLOCK_M = 5.0      # lowest point per 5 m block ...
GROUND_LOWEST_M = 15.0    # ... lowest such block within 15 m ...
GROUND_SMOOTH_M = 5.0     # ... smoothed: the ground estimate under the canopy
TOP_MIN_HEIGHT_M = 2.0    # a tree top stands at least 2 m above the ground estimate
TOP_MIN_DISTANCE_M = 1.5  # tops at least 1.5 m apart (planting distance about 2 m)
TOP_MIN_PROMINENCE_M = 0.5  # and at least 0.5 m above the lowest point within 1.5 m
CANOPY_RES_M = 0.25


def ground_from_surface(dsm: np.ndarray, land: np.ndarray, res: float, block_m: float = GROUND_BLOCK_M,
                        lowest_m: float = GROUND_LOWEST_M, smooth_m: float = GROUND_SMOOTH_M) -> np.ndarray:
    """Ground estimate from a surface model: the lowest land point in each block, the lowest block
    within `lowest_m`, smoothed. Only land cells (not water, inside the site) are used."""
    from scipy import ndimage as ndi

    bc = max(1, int(round(block_m / res)))
    h, w = dsm.shape
    hb, wb = -(-h // bc), -(-w // bc)
    pad = np.full((hb * bc, wb * bc), np.inf)
    pad[:h, :w] = np.where(land & np.isfinite(dsm), dsm, np.inf)
    blk = pad.reshape(hb, bc, wb, bc).min(axis=(1, 3))
    k = max(1, int(round(lowest_m / block_m))) | 1
    low = ndi.minimum_filter(blk, size=k)
    if np.isfinite(low).any():
        low[~np.isfinite(low)] = np.nanmedian(low[np.isfinite(low)])
    else:
        low[:] = 0
    full = np.repeat(np.repeat(low, bc, 0), bc, 1)[:h, :w]
    return ndi.gaussian_filter(full, smooth_m / res)


def tree_tops(dsm: np.ndarray, ground: np.ndarray, land: np.ndarray, res: float,
              min_height: float = TOP_MIN_HEIGHT_M, min_distance: float = TOP_MIN_DISTANCE_M,
              min_prominence: float = TOP_MIN_PROMINENCE_M):
    """Rows, columns and heights of tree tops: local maxima of the lightly smoothed surface."""
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max

    fill = np.where(np.isfinite(dsm), dsm, np.nanmin(dsm) if np.isfinite(dsm).any() else 0)
    sm = ndi.gaussian_filter(fill, 0.3 / res)
    chm = np.where(land, np.clip(sm - ground, 0, None), 0)
    d = max(1, int(round(min_distance / res)))
    pk = peak_local_max(chm, min_distance=d, threshold_abs=min_height, exclude_border=False)
    if len(pk) == 0:
        return pk, np.zeros(0), chm
    low = ndi.minimum_filter(sm, size=2 * d + 1)
    prom = sm[pk[:, 0], pk[:, 1]] - low[pk[:, 0], pk[:, 1]]
    pk = pk[prom >= min_prominence]
    return pk, chm[pk[:, 0], pk[:, 1]], chm


def canopy(dem_path, results_dir, log=print) -> dict:
    """Canopy height model and tree tops from a surface model, on a 0.25 m grid aligned to the site grid.

    Writes elevation/canopy_height_05m.tif (tallest value per 0.5 m cell), elevation/tree_tops.csv
    and elevation/canopy_info.json.
    """
    import pandas as pd
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import Affine

    from . import site as S

    rdir = Path(results_dir)
    site = S.load_site(rdir)
    g = site.grid
    f = int(round(g.res / CANOPY_RES_M))
    fine = S.Grid(g.transform * Affine.scale(1 / f), (g.shape[0] * f, g.shape[1] * f), g.crs, g.res / f)
    dsm = S.read_on_grid(dem_path, fine, resampling="bilinear").astype("float32")
    if dsm.ndim == 3:
        dsm = dsm[0]
    nod = native_info(dem_path)["nodata"]
    if nod is not None:
        dsm[dsm == nod] = np.nan
    dsm[(dsm < -500) | (dsm > 9000)] = np.nan
    up = lambda m: np.repeat(np.repeat(m, f, 0), f, 1)  # noqa: E731
    land = up(site.inside & ~site.water) & np.isfinite(dsm)
    ground = ground_from_surface(dsm, land, fine.res)
    pk, hts, chm = tree_tops(dsm, ground, land, fine.res)
    xs = fine.transform.c + (pk[:, 1] + 0.5) * fine.transform.a
    ys = fine.transform.f + (pk[:, 0] + 0.5) * fine.transform.e
    lon, lat = Transformer.from_crs(fine.crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    out = rdir / "elevation"
    out.mkdir(exist_ok=True)
    pd.DataFrame({"x": np.round(xs, 2), "y": np.round(ys, 2), "lon": np.round(lon, 7), "lat": np.round(lat, 7),
                  "height_m": np.round(hts, 1)}).to_csv(out / "tree_tops.csv", index=False)
    coarse = np.where(land, chm, np.nan).reshape(g.shape[0], f, g.shape[1], f)
    with np.errstate(all="ignore"):
        c05 = np.nanmax(coarse, axis=(1, 3)).astype("float32")
    with rasterio.open(out / "canopy_height_05m.tif", "w", driver="GTiff", width=g.shape[1], height=g.shape[0],
                       count=1, dtype="float32", crs=g.crs, transform=g.transform, nodata=float("nan"),
                       compress="deflate", predictor=3) as d:
        d.write(c05, 1)
    land_ha = float((site.inside & ~site.water).sum() * g.cell_ha)
    info = {
        "grid_res_m": fine.res, "trees": int(len(hts)), "land_ha": round(land_ha, 2),
        "trees_per_ha_of_land": round(len(hts) / land_ha, 1) if land_ha else None,
        "height_p10_p25_p50_p75_p90_m": [round(float(np.percentile(hts, q)), 1) for q in (10, 25, 50, 75, 90)]
        if len(hts) else None,
        "height_max_m": round(float(hts.max()), 1) if len(hts) else None,
        "settings": {"ground_block_m": GROUND_BLOCK_M, "ground_lowest_within_m": GROUND_LOWEST_M,
                     "ground_smooth_m": GROUND_SMOOTH_M, "top_min_height_m": TOP_MIN_HEIGHT_M,
                     "top_min_distance_m": TOP_MIN_DISTANCE_M, "top_min_prominence_m": TOP_MIN_PROMINENCE_M},
    }
    (out / "canopy_info.json").write_text(json.dumps(info, indent=2))
    log(json.dumps(info, indent=2))
    return info
