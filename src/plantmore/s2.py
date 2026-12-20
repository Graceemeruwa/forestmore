"""Sentinel-2 NDVI time series for a site (between drone flights).

Source: Sentinel-2 Level-2A from Microsoft Planetary Computer (free, no account).
Per scene: mean NDVI of clear land pixels inside the boundary. Clouds, cloud
shadow, snow and water are removed with the scene classification layer (SCL).
Scenes with less than `min_clear` of the site clear are skipped.

Values from processing baseline 04.00 onwards (from 25 Jan 2022) carry a +1000
offset, which is removed before computing NDVI.

Output CSV columns: date, ndvi, clear_frac, n_pixels, scenes
"""

from __future__ import annotations

import concurrent.futures as cf
from pathlib import Path

import numpy as np

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
# SCL classes kept: 4 vegetation, 5 bare soil, 7 unclassified (often thin-cloud-free land)
SCL_KEEP = (4, 5, 7)
CSV_COLUMNS = ["date", "ndvi", "clear_frac", "n_pixels", "scenes"]


def boa_offset(processing_baseline: str | None) -> int:
    """Reflectance offset for a scene: 1000 from baseline 04.00 onwards, else 0."""
    if not processing_baseline:
        return 0
    try:
        return 1000 if float(processing_baseline) >= 4.0 else 0
    except ValueError:
        return 0


def scene_stats(red, nir, scl, inside, offset: int = 0) -> dict:
    """Mean NDVI over clear land pixels inside the site."""
    red = red.astype("float32") - offset
    nir = nir.astype("float32") - offset
    clear = inside & np.isin(scl, SCL_KEEP) & (red > 0) & (nir > 0)
    n_inside = int(inside.sum())
    n = int(clear.sum())
    if n == 0:
        return {"ndvi": np.nan, "clear_frac": 0.0, "n_pixels": 0}
    ndvi = (nir[clear] - red[clear]) / (nir[clear] + red[clear])
    return {"ndvi": float(np.mean(ndvi)), "clear_frac": n / n_inside if n_inside else 0.0, "n_pixels": n}


def merge_days(rows: list[dict]):
    """One row per date (scenes from overlapping tiles on the same day are pixel-weighted)."""
    import pandas as pd

    if not rows:
        return pd.DataFrame(columns=CSV_COLUMNS)
    df = pd.DataFrame(rows)
    df = df[df["n_pixels"] > 0]
    if df.empty:
        return pd.DataFrame(columns=CSV_COLUMNS)
    df["w"] = df["ndvi"] * df["n_pixels"]
    g = df.groupby("date").agg(w=("w", "sum"), n_pixels=("n_pixels", "sum"),
                                clear_frac=("clear_frac", "max"), scenes=("ndvi", "size")).reset_index()
    g["ndvi"] = g["w"] / g["n_pixels"]
    g = g.drop(columns="w")
    g["ndvi"] = g["ndvi"].round(4)
    g["clear_frac"] = g["clear_frac"].round(3)
    return g[CSV_COLUMNS].sort_values("date").reset_index(drop=True)


MIN_PLAUSIBLE_NDVI = 0.05  # land below this is almost always haze or cloud the mask missed


def clean(df):
    """Drop scenes with implausibly low NDVI for vegetated land (missed cloud or haze)."""
    if df is None or len(df) == 0:
        return df
    return df[df["ndvi"] >= MIN_PLAUSIBLE_NDVI].reset_index(drop=True)


def monthly(df):
    """Monthly median NDVI from the daily table."""
    import pandas as pd

    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["month", "ndvi", "n_dates"])
    d = df.copy()
    d["month"] = pd.to_datetime(d["date"]).dt.to_period("M").dt.to_timestamp()
    return d.groupby("month").agg(ndvi=("ndvi", "median"), n_dates=("ndvi", "size")).reset_index()


def seasonal(df):
    """Median NDVI per season and year, so like is compared with like.

    Each year runs rains first, then the dry season that follows:
    wet season = Apr-Oct of year Y; dry season = Nov of Y to Mar of Y+1, counted as year Y.
    """
    import pandas as pd

    cols = ["year", "season", "ndvi", "n_dates"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols)
    d = df.copy()
    dt = pd.to_datetime(d["date"])
    m = dt.dt.month
    d["season"] = np.where(m.isin([11, 12, 1, 2, 3]), "dry", "wet")
    d["year"] = np.where(m <= 3, dt.dt.year - 1, dt.dt.year)
    g = d.groupby(["year", "season"]).agg(ndvi=("ndvi", "median"), n_dates=("ndvi", "size")).reset_index()
    g["season"] = pd.Categorical(g["season"], ["wet", "dry"])
    g = g.sort_values(["year", "season"]).reset_index(drop=True)
    g["season"] = g["season"].astype(str)
    g["ndvi"] = g["ndvi"].round(3)
    return g[cols]


def start_date(csv_path, default: str) -> str:
    """Day after the last date already in the CSV, or `default`."""
    import pandas as pd

    p = Path(csv_path)
    if not p.exists():
        return default
    df = pd.read_csv(p)
    if df.empty:
        return default
    last = pd.to_datetime(df["date"]).max()
    return (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def _read_scene(item, geom_utm, crs_site, min_clear):
    import planetary_computer as pc
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from rasterio.windows import from_bounds

    signed = pc.sign(item)
    a = signed.assets
    with rasterio.open(a["B04"].href) as r4:
        g = transform_geom(crs_site, r4.crs, geom_utm)
        from shapely.geometry import shape

        minx, miny, maxx, maxy = shape(g).bounds
        pad = 20
        win = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, r4.transform).round_offsets().round_lengths()
        red = r4.read(1, window=win, boundless=True, fill_value=0)
        tr = r4.window_transform(win)
    with rasterio.open(a["B08"].href) as r8:
        nir = r8.read(1, window=win, boundless=True, fill_value=0)
    with rasterio.open(a["SCL"].href) as rs:
        swin = from_bounds(*rasterio.windows.bounds(win, r4.transform), rs.transform)
        scl = rs.read(1, window=swin, out_shape=red.shape, boundless=True, fill_value=0,
                      resampling=Resampling.nearest)
    inside = geometry_mask([g], out_shape=red.shape, transform=tr, invert=True, all_touched=False)
    stats = scene_stats(red, nir, scl, inside, boa_offset(item.properties.get("s2:processing_baseline")))
    stats["date"] = item.datetime.strftime("%Y-%m-%d")
    stats["id"] = item.id
    return stats if stats["clear_frac"] >= min_clear else None


# ---------------------------------------------------------------- NDVI maps at flight dates

def utm_crs(boundary) -> str:
    """The UTM zone of the site (EPSG:32631 for Ibadan), so a site anywhere gets metre pixels."""
    return boundary.estimate_utm_crs().to_string()


def site_grid_10m(boundary, crs: str | None = None, res: float = 10.0, pad: float = 20.0):
    """(transform, (height, width), crs) of a 10 m grid over the boundary, snapped to multiples of `res`."""
    import math

    crs = crs or utm_crs(boundary)
    from rasterio.transform import from_origin

    minx, miny, maxx, maxy = boundary.to_crs(crs).total_bounds
    minx, miny = math.floor((minx - pad) / res) * res, math.floor((miny - pad) / res) * res
    maxx, maxy = math.ceil((maxx + pad) / res) * res, math.ceil((maxy + pad) / res) * res
    w, h = int(round((maxx - minx) / res)), int(round((maxy - miny) / res))
    return from_origin(minx, maxy, res, res), (h, w), crs


SCL_WATER = 6
WATER_BAND = "water share of clear looks (MNDWI > 0)"


def scene_ndvi_on_grid(item, transform, shape, crs, sign=True):
    """Per-pixel NDVI and water of one scene on the target grid.

    NDVI: NaN where not clear land (SCL not 4, 5 or 7). Water: 1 where MNDWI = (green - SWIR1) / (green + SWIR1)
    is above 0 (Xu 2006), 0 where it is not, NaN where cloud, shadow or no data (SCL not 4-7).
    Returns (ndvi, water, mndwi)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    if sign:
        import planetary_computer as pc

        item = pc.sign(item)
    h, w = shape
    out = {}
    for band in ("B03", "B04", "B08", "B11", "SCL"):
        with rasterio.open(item.assets[band].href) as src, WarpedVRT(
                src, crs=crs, transform=transform, width=w, height=h, resampling=Resampling.nearest,
                src_nodata=0, nodata=0) as vrt:
            out[band] = vrt.read(1)
    off = boa_offset(item.properties.get("s2:processing_baseline"))
    red = out["B04"].astype("float32") - off
    nir = out["B08"].astype("float32") - off
    clear = np.isin(out["SCL"], SCL_KEEP) & (red > 0) & (nir > 0)
    ndvi = np.full(shape, np.nan, dtype="float32")
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi[clear] = (nir[clear] - red[clear]) / (nir[clear] + red[clear])
    green = out["B03"].astype("float32") - off
    swir = out["B11"].astype("float32") - off
    seen = np.isin(out["SCL"], SCL_KEEP + (SCL_WATER,)) & (green > 0) & (swir > 0)
    water = np.full(shape, np.nan, dtype="float32")
    mndwi = np.full(shape, np.nan, dtype="float32")
    with np.errstate(divide="ignore", invalid="ignore"):
        mndwi[seen] = (green[seen] - swir[seen]) / (green[seen] + swir[seen])
    water[seen] = (mndwi[seen] > 0).astype("float32")
    return ndvi, water, mndwi


def search_scenes(boundary, start: str, end: str, max_cloud: float = 70):
    import planetary_computer as pc
    import pystac_client

    bbox = list(boundary.to_crs(4326).total_bounds)
    cat = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    return list(cat.search(collections=[COLLECTION], bbox=bbox, datetime=f"{start}/{end}",
                           query={"eo:cloud_cover": {"lt": max_cloud}}).items())


def ndvi_composite(boundary, center: str, days: int = 45, max_cloud: float = 70, searcher=None, reader=None,
                   log=print) -> dict:
    """Median NDVI of clear observations within +/- `days` of `center` (YYYY-MM-DD), per 10 m pixel."""
    import pandas as pd

    searcher = searcher or search_scenes
    reader = reader or scene_ndvi_on_grid
    c = pd.Timestamp(center)
    start, end = (c - pd.Timedelta(days=days)).strftime("%Y-%m-%d"), (c + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    transform, shape, crs = site_grid_10m(boundary)
    items = searcher(boundary, start, end, max_cloud)
    stack, wstack, mstack, dates = [], [], [], []
    blank = np.full(shape, np.nan, "float32")
    for it in items:
        try:
            r = reader(it, transform, shape, crs)
        except Exception as e:
            log(f"skip {getattr(it, 'id', '?')}: {type(e).__name__}: {e}")
            continue
        r = r if isinstance(r, tuple) else (r,)
        a, w, mi = (tuple(r) + (blank, blank))[:3]
        if np.isfinite(a).any() or np.isfinite(w).any():
            stack.append(a)
            wstack.append(w)
            mstack.append(mi)
            dates.append(it.datetime.strftime("%Y-%m-%d"))
    log(f"{center}: {len(items)} scenes in {start}..{end}, {len(stack)} with clear pixels")
    if stack:
        arr = np.stack(stack)
        n = np.isfinite(arr).sum(axis=0)
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(arr, axis=0).astype("float32")
                wshare = np.nanmean(np.stack(wstack), axis=0).astype("float32")
                mmed = np.nanmedian(np.stack(mstack), axis=0).astype("float32")
    else:
        n = np.zeros(shape, "int16")
        med = np.full(shape, np.nan, "float32")
        wshare = np.full(shape, np.nan, "float32")
        mmed = np.full(shape, np.nan, "float32")
    return {"ndvi": med, "n_obs": n.astype("int16"), "water": wshare, "mndwi": mmed, "transform": transform, "crs": crs,
            "dates": sorted(set(dates)), "window": [start, end]}


def write_composite(comp: dict, tif_path, json_path=None):
    import json

    import rasterio

    h, w = comp["ndvi"].shape
    prof = dict(driver="GTiff", width=w, height=h, count=4, dtype="float32", crs=comp["crs"],
                transform=comp["transform"], nodata=float("nan"), compress="deflate")
    Path(tif_path).parent.mkdir(parents=True, exist_ok=True)
    water = comp.get("water")
    with rasterio.open(tif_path, "w", **prof) as d:
        d.write(comp["ndvi"], 1)
        d.write(comp["n_obs"].astype("float32"), 2)
        d.write(water if water is not None else np.full((h, w), np.nan, "float32"), 3)
        d.set_band_description(1, "NDVI median")
        d.set_band_description(2, "clear observations")
        d.write(comp.get("mndwi", np.full((h, w), np.nan, "float32")), 4)
        d.set_band_description(3, WATER_BAND)
        d.set_band_description(4, "MNDWI median")
    if json_path:
        Path(json_path).write_text(json.dumps({"dates": comp["dates"], "window": comp["window"],
                                               "n_scenes": len(comp["dates"]),
                                               "complete": bool(comp.get("complete", True))}, indent=2))


DRY_SEASON_MONTH = 12   # one satellite map per dry season, centred on mid-December


def dry_season(month: str) -> int:
    """Dry season (Nov-Mar) a month belongs to, named by the year it starts in; -1 for rainy-season months."""
    y, m = int(month[:4]), int(month[5:7])
    return y if m in (11, 12) else (y - 1 if m <= 3 else -1)


def satellite_months(cfg: dict, flights: list[str], today: str | None = None) -> list[str]:
    """Satellite-only months for a site: `satellite_dates` listed in site.yaml, plus, with
    `satellite: {every_dry_season: true, from: YYYY}`, mid-December of every year from YYYY on whose dry
    season has no drone flight and whose 45-day window has started."""
    import pandas as pd

    months = {str(m)[:7] for m in (cfg.get("satellite_dates") or [])}
    sat = cfg.get("satellite") or {}
    if sat.get("every_dry_season"):
        now = pd.Timestamp(today) if today else pd.Timestamp.today()
        start = int(sat.get("from", min([int(f[:4]) for f in flights] or [2019])))
        flown = {dry_season(f) for f in flights}
        for y in range(start, now.year + 1):
            if y in flown:
                continue
            if pd.Timestamp(f"{y}-{DRY_SEASON_MONTH:02d}-15") - pd.Timedelta(days=45) <= now:
                months.add(f"{y}-{DRY_SEASON_MONTH:02d}")
    return sorted(months)


def _complete(json_path) -> bool:
    """Whether a map's 45-day window had ended when it was made (else it is redone on the next run)."""
    import json

    import pandas as pd

    try:
        d = json.loads(Path(json_path).read_text())
    except Exception:
        return False
    if "complete" in d:
        return bool(d["complete"])
    try:   # older record: complete once its window has ended
        return pd.Timestamp(d["window"][1]) < pd.Timestamp.today().normalize()
    except (ValueError, TypeError, KeyError, IndexError):
        return True


def _water_band(path):
    """Description of band 3 (the water band) of an existing map, or None."""
    import rasterio

    try:
        with rasterio.open(path) as src:
            return src.descriptions[2] if src.count >= 3 else None
    except Exception:
        return None


def pending_months(results_dir, extra: list[str] | None = None) -> list[str]:
    """Satellite-only months (from `extra`) whose map is missing or not complete, newest first."""
    rdir = Path(results_dir)
    out = []
    for m in sorted(set(extra or []), reverse=True):
        f = rdir / "satellite" / m / "s2_ndvi.tif"
        if not (f.exists() and _water_band(f) == WATER_BAND and _complete(f.with_suffix(".json"))):
            out.append(m)
    return out


def update_flight_maps(results_dir, boundary=None, days: int = 45, redo: bool = False, log=print,
                       extra: list[str] | None = None, today: str | None = None, **kw) -> list[str]:
    """Write <flight>/s2_ndvi.tif (+ .json) for every flight folder (YYYY-MM) that lacks one, and
    satellite/<YYYY-MM>/s2_ndvi.tif for each extra month (satellite-only dates between flights)."""
    import geopandas as gpd

    rdir = Path(results_dir)
    boundary = boundary if boundary is not None else gpd.read_file(rdir / "site_boundary.geojson")
    targets = [(p.name, p) for p in sorted(rdir.glob("*")) if (p / "summary.json").exists()]
    targets += [(m, rdir / "satellite" / m) for m in sorted(set(extra or []))]
    done = []
    for month, fdir in targets:
        out = fdir / "s2_ndvi.tif"
        if out.exists() and not redo and _water_band(out) == WATER_BAND and _complete(fdir / "s2_ndvi.json"):
            continue
        fdir.mkdir(parents=True, exist_ok=True)
        comp = ndvi_composite(boundary, f"{month}-15", days=days, log=log, **kw)
        import pandas as pd

        try:
            comp["complete"] = pd.Timestamp(comp["window"][1]) < pd.Timestamp(today or pd.Timestamp.today().date())
        except (ValueError, TypeError):
            comp["complete"] = True
        write_composite(comp, out, fdir / "s2_ndvi.json")
        done.append(month)
    return done


def fetch_ndvi(boundary, start: str, end: str, max_cloud: float = 70, min_clear: float = 0.6,
               workers: int = 8, log=print):
    """Daily NDVI rows for the site between start and end (YYYY-MM-DD)."""
    import planetary_computer as pc
    import pystac_client

    b = boundary.to_crs(4326)
    bbox = list(b.total_bounds)
    site_crs = utm_crs(boundary)
    geom_utm = boundary.to_crs(site_crs).union_all().__geo_interface__
    cat = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    items = list(cat.search(collections=[COLLECTION], bbox=bbox, datetime=f"{start}/{end}",
                            query={"eo:cloud_cover": {"lt": max_cloud}}).items())
    log(f"{len(items)} scenes with cloud cover < {max_cloud}% between {start} and {end}")
    rows, errors = [], 0
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(_read_scene, it, geom_utm, site_crs, min_clear): it.id for it in items}
        for f in cf.as_completed(futs):
            try:
                r = f.result()
                if r:
                    rows.append(r)
            except Exception as e:  # one bad scene should not stop the series
                errors += 1
                log(f"skip {futs[f]}: {type(e).__name__}: {e}")
    log(f"{len(rows)} clear scenes kept, {errors} errors")
    return rows


def update_csv(boundary, csv_path, default_start="2019-01-01", end=None, log=print, **kw):
    """Append new dates to the CSV (creates it if missing). Returns the full table."""
    import datetime as dt

    import pandas as pd

    end = end or dt.date.today().isoformat()
    start = start_date(csv_path, default_start)
    if start > end:
        log("already up to date")
        return pd.read_csv(csv_path)
    new = merge_days(fetch_ndvi(boundary, start, end, log=log, **kw))
    p = Path(csv_path)
    if p.exists():
        old = pd.read_csv(p)
        df = pd.concat([old, new]).drop_duplicates("date", keep="last").sort_values("date")
    else:
        df = new
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    log(f"{len(new)} new dates, {len(df)} total -> {p}")
    return df
