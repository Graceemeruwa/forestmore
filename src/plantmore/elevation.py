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
