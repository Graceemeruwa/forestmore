"""Automatic image analysis for any boundary (the app's Image analysis tab).

A job (analysis_jobs/<id>.yaml + <id>.geojson) lists the processes to run. Everything comes from free, open data on
Microsoft Planetary Computer:

- Sentinel-2 L2A: one cloud-free composite per year (median of clear looks within +/- `days` of the centre date),
  bands B02 B03 B04 B08 B11 B12 at 10 m.
- ESA WorldCover 2021 (10 m): training labels for the land use / land cover (LULC) classification.
- Copernicus DEM GLO-30: elevation and slope.

Processes:
  indices   NDVI, MNDWI, NDBI, BSI maps per year
  lulc      Random Forest LULC per year, trained on a stratified sample of WorldCover labels
  accuracy  agreement with WorldCover on held-out points (overall, kappa, per class, confusion matrix), and a
            stratified random sample of points for the student to label (true accuracy, Olofsson et al. 2014)
  change    LULC transition matrix (ha) and NDVI change between the first and last year
  mca       multi-criteria analysis: weighted overlay of standardised criteria with exclusions

Outputs go to results/analysis/<id>/ with summary.json (what was made, numbers) and status.json (progress).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
SCL_KEEP = (4, 5, 6, 7, 11)          # vegetation, bare, water, unclassified, snow: not cloud or shadow
MAX_HA = 250000                      # keep a job within the free runner's memory and time
# pixel size by area: 10 m up to 20,000 ha, then 20 m, then 30 m (Sentinel-2 averaged to the coarser grid)
RES_STEPS = [(20000, 10.0), (80000, 20.0), (MAX_HA, 30.0)]
MAX_SCENES = 15

# ESA WorldCover classes -> name, colour
LULC = {10: ("Tree cover", "#00441b"), 20: ("Shrubland", "#238b45"), 30: ("Grassland", "#74c476"),
        40: ("Cropland", "#c7e9a0"), 50: ("Built-up", "#d7191c"), 60: ("Bare / sparse vegetation", "#bdb5a6"),
        70: ("Snow and ice", "#f0f0f0"), 80: ("Water", "#2171b5"), 90: ("Herbaceous wetland", "#41ab5d"),
        95: ("Mangroves", "#006d2c"), 100: ("Moss and lichen", "#d9d9c3")}
# vegetation classes in shades of green (dark = woody, light = herbaceous/crops), built-up red, bare grey, water blue
PROCESSES = {"indices": "Vegetation and water indices (NDVI, MNDWI, NDBI, BSI)",
             "lulc": "Land use / land cover classification (Random Forest)",
             "change": "Change analysis (first to last year)",
             "accuracy": "Accuracy assessment (agreement with ESA WorldCover + points to label)",
             "mca": "Multi-criteria analysis (weighted overlay)"}
# MCA criteria: key -> (label, default direction, default weight)
CHANGE_NDVI = 0.15   # a class change counts only where NDVI changed by this much beyond the site-wide shift

CRITERIA = {"slope": ("Slope (degrees)", "lower", 1.0), "elevation": ("Elevation (m)", "lower", 0.0),
            "ndvi": ("Vegetation greenness (NDVI)", "higher", 1.0),
            "dist_water": ("Distance to water (m)", "lower", 1.0),
            "dist_built": ("Distance to built-up (m)", "higher", 0.0)}


# ---------------------------------------------------------------- helpers

def _status(out: Path, step: str, done: int, total: int, state: str = "running", error: str | None = None):
    s = {"state": state, "step": step, "done": done, "total": total, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                          time.gmtime())}
    if error:
        s["error"] = error
    (out / "status.json").write_text(json.dumps(s, indent=1))


def _catalog():
    import planetary_computer as pc
    import pystac_client

    return pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)


def _warp(href, transform, shape, crs, resampling="nearest", nodata=0, dtype="float32"):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    h, w = shape
    with rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=transform, width=w, height=h,
                                               resampling=getattr(Resampling, resampling), src_nodata=nodata,
                                               nodata=nodata) as vrt:
        return vrt.read(1).astype(dtype)


def write_tif(path, arr, transform, crs, nodata=None):
    import rasterio

    prof = dict(driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype=str(arr.dtype), crs=crs,
                transform=transform, compress="deflate")
    if nodata is not None:
        prof["nodata"] = nodata
    with rasterio.open(path, "w", **prof) as o:
        o.write(arr, 1)


MAX_PNG_PX = 1000


def png_overlay(path, rgba: np.ndarray):
    """Map picture for the app (at most MAX_PNG_PX on the long side, so large areas stay light)."""
    from PIL import Image

    im = Image.fromarray(rgba, "RGBA")
    if max(im.size) > MAX_PNG_PX:
        f = MAX_PNG_PX / max(im.size)
        im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.NEAREST)
    im.save(path)


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def class_rgba(cls: np.ndarray, inside: np.ndarray) -> np.ndarray:
    out = np.zeros(cls.shape + (4,), "uint8")
    for k, (_, col) in LULC.items():
        m = (cls == k) & inside
        out[m, :3] = _hex(col)
        out[m, 3] = 220
    return out


def ramp_rgba(a: np.ndarray, inside: np.ndarray, lo: float, hi: float, colors) -> np.ndarray:
    """Continuous values on a colour ramp (list of hex), transparent outside."""
    cs = np.array([_hex(c) for c in colors], float)
    t = np.clip((a - lo) / (hi - lo), 0, 1)
    t = np.where(np.isfinite(t), t, 0) * (len(cs) - 1)
    i = np.minimum(t.astype(int), len(cs) - 2)
    f = (t - i)[..., None]
    rgb = cs[i] * (1 - f) + cs[i + 1] * f
    out = np.zeros(a.shape + (4,), "uint8")
    ok = inside & np.isfinite(a)
    out[ok, :3] = rgb[ok].astype("uint8")
    out[ok, 3] = 220
    return out


# ---------------------------------------------------------------- data

def composite(boundary, center: str, transform, shape, crs, days: int = 45, log=print, catalog=None) -> dict:
    """Median surface reflectance (0-1) of clear looks per band, and number of clear looks."""
    import pandas as pd

    cat = catalog or _catalog()          # the catalog signs the items (sign_inplace)
    c = pd.Timestamp(center)
    start, end = (c - pd.Timedelta(days=days)).strftime("%Y-%m-%d"), (c + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    bbox = list(boundary.to_crs(4326).total_bounds)
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}",
                            query={"eo:cloud_cover": {"lt": 80}}).items())
    n_px = shape[0] * shape[1]
    keep = MAX_SCENES if n_px <= 2_500_000 else 8          # large grids: fewer scenes to stay within memory
    # an area can span several Sentinel-2 tiles: keep the clearest scenes of every tile, not of the whole set
    tiles: dict = {}
    for it in sorted(items, key=lambda it: it.properties.get("eo:cloud_cover", 100)):
        t = it.properties.get("s2:mgrs_tile") or (it.id.split("_")[-2] if it.id.count("_") >= 2 else "one")
        tiles.setdefault(t, []).append(it)
    per = max(keep // max(len(tiles), 1), 4)
    items = [it for group in tiles.values() for it in group[:per]]
    log(f"{center}: {len(items)} scenes from {len(tiles)} tile(s) in {start}..{end}")
    stacks = {b: [] for b in BANDS}
    used = []
    for it in items:
        try:
            scl = _warp(it.assets["SCL"].href, transform, shape, crs, dtype="uint8")
            clear = np.isin(scl, SCL_KEEP)
            if clear.mean() < 0.05:
                continue
            base = it.properties.get("s2:processing_baseline") or "0"
            off = 1000 if base >= "04.00" else 0
            for b in BANDS:
                a = _warp(it.assets[b].href, transform, shape, crs,
                          resampling="bilinear" if abs(transform.a) <= 10 else "average")
                a = (a - off) / 10000.0
                a[~clear | (a <= 0)] = np.nan
                stacks[b].append(a)
            used.append(it.datetime.strftime("%Y-%m-%d") if getattr(it, "datetime", None) else it.id)
        except Exception as e:  # one bad scene should not stop the job
            log(f"  skip {it.id}: {type(e).__name__}: {e}")
    if not stacks["B04"]:
        raise RuntimeError(f"no clear Sentinel-2 scenes around {center}")
    import warnings

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in BANDS:
            out[b] = np.nanmedian(np.stack(stacks[b]), axis=0).astype("float32")
        out["n"] = np.isfinite(np.stack(stacks["B04"])).sum(0).astype("int16")
    out["scenes"] = len(stacks["B04"])
    out["dates"] = sorted(set(used))
    out["window"] = [start, end]
    return out


def indices(c: dict) -> dict:
    b, g, r, n, s1, s2 = (c[k] for k in BANDS)
    with np.errstate(all="ignore"):
        return {"ndvi": (n - r) / (n + r), "mndwi": (g - s1) / (g + s1), "ndbi": (s1 - n) / (s1 + n),
                "bsi": ((s1 + r) - (n + b)) / ((s1 + r) + (n + b))}


def mosaic(collection: str, asset: str, boundary, transform, shape, crs, resampling="nearest", catalog=None,
           pick=None):
    cat = catalog or _catalog()
    bbox = list(boundary.to_crs(4326).total_bounds)
    items = list(cat.search(collections=[collection], bbox=bbox).items())
    if pick:
        items = [it for it in items if pick(it)] or items
    out = np.zeros(shape, "float32")
    for it in items:
        a = _warp(it.assets[asset].href, transform, shape, crs, resampling=resampling)
        out = np.where(out == 0, a, out)
    return out


def worldcover(boundary, transform, shape, crs, catalog=None) -> np.ndarray:
    return mosaic("esa-worldcover", "map", boundary, transform, shape, crs, catalog=catalog,
                  pick=lambda it: str(it.properties.get("esa_worldcover:product_version", "")).startswith("2")
                  ).astype("uint8")


def dem(boundary, transform, shape, crs, catalog=None) -> np.ndarray:
    d = mosaic("cop-dem-glo-30", "data", boundary, transform, shape, crs, resampling="bilinear", catalog=catalog)
    d[d == 0] = np.nan
    return d


def slope_deg(d: np.ndarray, res: float) -> np.ndarray:
    gy, gx = np.gradient(d, res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")


# ---------------------------------------------------------------- LULC

def feature_stack(c: dict, ix: dict) -> np.ndarray:
    return np.stack([c[b] for b in BANDS] + [ix[k] for k in ("ndvi", "mndwi", "ndbi", "bsi")]).astype("float32")


def stratified_pixels(labels: np.ndarray, ok: np.ndarray, per_class, rng, min_px: int = 20):
    """Random pixels per class; per_class is one number for all classes or {class code: number}."""
    rows, cols, ys = [], [], []
    for k in np.unique(labels[ok]):
        rr, cc = np.where(ok & (labels == k))
        want = per_class.get(int(k), 0) if isinstance(per_class, dict) else per_class
        if len(rr) < min_px or want <= 0:
            continue
        i = rng.choice(len(rr), min(want, len(rr)), replace=False)
        rows += list(rr[i]); cols += list(cc[i]); ys += [int(k)] * len(i)
    return np.array(rows), np.array(cols), np.array(ys)


def classify(feats: np.ndarray, labels: np.ndarray, inside: np.ndarray, seed: int = 0, per_class: int = 600,
             test_share: float = 0.3):
    """Random Forest trained on WorldCover labels. Returns (class map, agreement dict)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    rng = np.random.default_rng(seed)
    ok = inside & np.isfinite(feats).all(0) & (labels > 0)
    r, c, y = stratified_pixels(labels, ok, per_class, rng)
    if len(np.unique(y)) < 2:
        raise RuntimeError("fewer than two land cover classes in the area; LULC needs at least two")
    X = feats[:, r, c].T
    test = rng.random(len(y)) < test_share
    m = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(X[~test], y[~test])
    pred = m.predict(X[test])
    classes = sorted(np.unique(y))
    cm = confusion_matrix(y[test], pred, labels=classes)
    ua = {LULC[k][0]: round(100 * cm[i, i] / max(cm[:, i].sum(), 1), 1) for i, k in enumerate(classes)}
    pa = {LULC[k][0]: round(100 * cm[i, i] / max(cm[i, :].sum(), 1), 1) for i, k in enumerate(classes)}
    agree = {"overall_pct": round(100 * float((pred == y[test]).mean()), 1),
             "kappa": round(float(cohen_kappa_score(y[test], pred)), 2), "test_points": int(test.sum()),
             "train_points": int((~test).sum()), "users_pct": ua, "producers_pct": pa,
             "classes": [LULC[k][0] for k in classes], "confusion": cm.tolist(),
             "importance": dict(zip(BANDS + ["NDVI", "MNDWI", "NDBI", "BSI"],
                                    [round(float(v), 3) for v in m.feature_importances_]))}
    m = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(X, y)
    good = inside & np.isfinite(feats).all(0)
    out = np.zeros(inside.shape, "uint8")
    if good.any():
        out[good] = m.predict(feats[:, good].T)
    return out, agree


MIN_PER_CLASS = 50           # Congalton & Green; Olofsson et al. (2014)
DEFAULT_MARGIN_PCT = 5.0     # +/- 5 percentage points of overall accuracy at 95% confidence
EXPECTED_UA = 0.85           # used for a class without an agreement estimate


def sample_size(pixels: dict, expected_ua: dict | None = None, margin_pct: float = DEFAULT_MARGIN_PCT,
                min_per_class: int = MIN_PER_CLASS, max_total: int = 1500) -> dict:
    """Points to label for a stratified random sample (Olofsson et al. 2014, eq. 13; Cochran 1977).

    n = (sum_i W_i S_i / S)^2, W_i = mapped share of class i, S_i = sqrt(U_i (1 - U_i)) with U_i the expected
    user's accuracy, S = target standard error of overall accuracy (margin / 1.96). Each class gets at least
    min_per_class points (or all its pixels); the rest is shared in proportion to class area.
    pixels: {class: mapped pixel count}. Returns {"total", "by_class", "formula_n", "target_se", "margin_pct"}."""
    import math

    tot = sum(pixels.values())
    if tot == 0:
        return {"total": 0, "by_class": {}, "formula_n": 0, "target_se": 0, "margin_pct": margin_pct}
    se = margin_pct / 100 / 1.96
    ws = 0.0
    for c, n in pixels.items():
        u = min(max((expected_ua or {}).get(c, EXPECTED_UA), 0.5), 0.97)
        ws += n / tot * math.sqrt(u * (1 - u))
    n_formula = math.ceil((ws / se) ** 2)
    alloc = {c: min(min_per_class, n) for c, n in pixels.items()}
    extra = max(min(n_formula, max_total) - sum(alloc.values()), 0)
    for c, n in pixels.items():
        alloc[c] = min(n, alloc[c] + round(extra * n / tot))
    return {"total": int(sum(alloc.values())), "by_class": {c: int(v) for c, v in alloc.items()},
            "formula_n": int(n_formula), "target_se": round(se, 4), "margin_pct": margin_pct}


def labelling_points(cls: np.ndarray, inside: np.ndarray, transform, crs, per_class=MIN_PER_CLASS, seed: int = 1):
    """Stratified random sample of the LULC map for the student to label (map class kept in a separate key)."""
    import pandas as pd
    from pyproj import Transformer

    rng = np.random.default_rng(seed)
    r, c, y = stratified_pixels(cls, inside & (cls > 0), per_class, rng, min_px=1)
    xs, ys = transform * (c + 0.5, r + 0.5)
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(xs, ys)
    order = rng.permutation(len(y))
    ids = [f"P{i + 1:03d}" for i in range(len(y))]
    pts = pd.DataFrame({"point_id": ids, "lon": np.round(np.asarray(lon)[order], 6),
                        "lat": np.round(np.asarray(lat)[order], 6), "reference_class": ""})
    key = pd.DataFrame({"point_id": ids, "map_class": [LULC[int(k)][0] for k in y[order]]})
    return pts, key


def olofsson(labels, key, areas_ha: dict):
    """True accuracy from the student's labels: stratified estimators (Olofsson et al. 2014).

    labels: point_id, reference_class; key: point_id, map_class; areas_ha: mapped area per class."""
    import pandas as pd

    d = labels.merge(key, on="point_id")
    d = d[d.reference_class.astype(str).str.strip() != ""]
    tot = sum(areas_ha.values())
    oa = var = 0.0
    rows = []
    for h, a in areas_ha.items():
        s = d[d.map_class == h]
        if len(s) == 0:
            continue
        w = a / tot
        hit = (s.reference_class == h).astype(float)
        oa += w * hit.mean()
        if len(s) > 1:
            var += w ** 2 * hit.var(ddof=1) / len(s)
        rows.append({"Class": h, "Points": len(s), "User's accuracy (%)": round(100 * hit.mean(), 1)})
    return round(100 * oa, 1), round(100 * 1.96 * var ** 0.5, 1), pd.DataFrame(rows)


# ---------------------------------------------------------------- MCA

def standardise(a: np.ndarray, direction: str, inside: np.ndarray) -> np.ndarray:
    """0-1 score from the 2nd to 98th percentile inside the area; 'higher' = higher values score higher."""
    v = a[inside & np.isfinite(a)]
    if v.size == 0:
        return np.zeros_like(a)
    lo, hi = np.percentile(v, [2, 98])
    s = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    return (s if direction == "higher" else 1 - s).astype("float32")


def mca(layers: dict, spec: dict, inside: np.ndarray, excluded: np.ndarray) -> tuple[np.ndarray, dict]:
    """Weighted linear combination. spec: {criterion: {"weight": w, "direction": "higher"/"lower"}}."""
    use = {k: v for k, v in spec.items() if float(v.get("weight", 0)) > 0 and k in layers
           and np.isfinite(layers[k][inside]).any()}
    if not use:
        raise RuntimeError("multi-criteria analysis needs at least one criterion with a weight above 0")
    wsum = sum(float(v["weight"]) for v in use.values())
    score = np.zeros(inside.shape, "float32")
    for k, v in use.items():
        score += float(v["weight"]) / wsum * np.nan_to_num(standardise(layers[k], v.get("direction", "higher"),
                                                                        inside))
    score[~inside | excluded] = np.nan
    return score, {k: round(float(v["weight"]) / wsum, 3) for k, v in use.items()}


LAYER_INFO = {
    "ndvi": "NDVI (Normalised Difference Vegetation Index) = (NIR - Red) / (NIR + Red). Higher values mean greener, "
            "denser vegetation: below 0.2 bare ground, built-up or water; 0.2-0.5 grass, shrubs or crops; above 0.6 "
            "dense green vegetation such as forest.",
    "mndwi": "MNDWI (Modified Normalised Difference Water Index, Xu 2006) = (Green - SWIR1) / (Green + SWIR1). "
             "Values above 0 are usually open water; darker blue means wetter.",
    "ndbi": "NDBI (Normalised Difference Built-up Index) = (SWIR1 - NIR) / (SWIR1 + NIR). Higher values (red) "
            "point to built-up areas and bare surfaces; vegetation is low.",
    "bsi": "BSI (Bare Soil Index) = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue)). Higher values "
           "(brown) mean more exposed soil.",
    "lulc": "Land use / land cover from a Random Forest classification of the Sentinel-2 image, trained on ESA "
            "WorldCover 2021 classes. Each colour is one class (see the legend).",
    "ndvi_change": "Change in NDVI between the first and last year (last minus first). Green: greener than before; "
                   "red: less green (clearing, farming, fire or drought); pale yellow: little change.",
    "lulc_change": "Places whose land cover class changed between the first and last year, coloured by the new "
                   "class. A change counts only where the class differs and NDVI changed by at least 0.15 beyond the "
                   "site-wide shift between the two years.",
    "mca_score": "Multi-criteria score from 0 (least suitable, red) to 1 (most suitable, green): the weighted "
                 "average of the chosen criteria, each scaled from 0 to 1 within the area. Grey/empty: left out "
                 "(constraint land covers).",
    "criterion": "One input criterion of the multi-criteria analysis, in its own units (before scaling).",
}


def layer_kind(name: str) -> str:
    for k in ("ndvi_change", "lulc_change", "mca_score", "criterion", "ndvi", "mndwi", "ndbi", "bsi", "lulc"):
        if name.startswith(k):
            return k
    return name


def methods_text(summary: dict, layer: str | None = None) -> str:
    """Plain-text methods for a download: data, dates, settings, processing and (for one layer) what it shows."""
    st_ = summary.get("settings", {})
    n = summary.get("numbers", {})
    yrs = summary.get("years", [])
    cen = st_.get("center", "12-15")
    season = "dry season (mid-December)" if cen.startswith("12") else "rainy season (mid-July)" if cen.startswith(
        "07") else f"centred on {cen}"
    L = [f"GeoForest image analysis: {summary.get('title') or summary.get('id')}", "",
         f"Processed: {summary.get('created', '')}"]
    if layer:
        o = summary.get("outputs", {}).get(layer, {})
        L += ["", f"THIS FILE: {o.get('label', layer)}", LAYER_INFO.get(layer_kind(layer), "")]
    L += ["", "STUDY AREA",
          f"Boundary: {st_.get('boundary', '')}; area {summary.get('area_ha', 0):,} ha.",
          f"Grid: {summary.get('res_m', 10):g} m pixels, {summary.get('crs', '')} (UTM).", "",
          "DATA",
          f"Sentinel-2 Level-2A surface reflectance (ESA Copernicus; Microsoft Planetary Computer). One cloud-free "
          f"composite for each of the years {', '.join(map(str, yrs))} (two separate snapshots, not a yearly series): "
          f"the per-pixel median of cloud- and shadow-free looks (scene classification layer) within "
          f"+/- {st_.get('days', 45)} days of the {season}, scenes with less than {st_.get('max_cloud_pct', 80)}% "
          f"cloud, the clearest scenes of each Sentinel-2 tile."]
    for y in yrs:
        w = n.get(f"window_{y}") or ["", ""]
        d = n.get(f"dates_{y}") or []
        L.append(f"  {y}: {n.get(f'scenes_{y}', '?')} scene tiles" + (f" from {len(d)} dates" if d else "")
                 + f" between {w[0]} and {w[1]}" + (f" ({', '.join(d)})" if d else "") + ".")
    L += ["ESA WorldCover 2021 v200 (10 m): training labels for the land cover classification.",
          "Copernicus DEM GLO-30: elevation and slope (multi-criteria analysis).", "", "PROCESSING"]
    procs = summary.get("processes", [])
    if "indices" in procs:
        L.append("- Indices: NDVI, MNDWI, NDBI and BSI from the composite bands.")
    if "lulc" in procs:
        L.append("- Land cover: Random Forest (200 trees, scikit-learn) on bands B2, B3, B4, B8, B11, B12 and the "
                 "four indices; trained on a stratified random sample of WorldCover pixels (up to 600 per class), "
                 "30% held out to measure agreement.")
        for y in yrs:
            a = n.get(f"agreement_{y}")
            if a:
                L.append(f"  {y}: agreement with WorldCover {a['overall_pct']}% overall, kappa {a['kappa']} "
                         f"({a['test_points']} held-out points). This is agreement with WorldCover, not accuracy "
                         f"against field or image reference data.")
    if "change" in procs and n.get("change_rule"):
        r = n["change_rule"]
        L.append(f"- Change ({yrs[0]} to {yrs[-1]}): post-classification comparison; a pixel changes class only "
                 f"where the classes differ and NDVI changed by at least {r['ndvi_min']} beyond the site-wide "
                 f"shift of {r['ndvi_shift']:+.3f}; elsewhere it keeps its {yrs[0]} class. "
                 f"{n.get('changed_ha', 0):,} ha changed class.")
    if "accuracy" in procs:
        p = summary.get("outputs", {}).get("points_to_label", {}).get("plan") or {}
        if p:
            L.append(f"- Accuracy sample: {p.get('total')} stratified random points on the {yrs[-1]} map, sized for "
                     f"+/- {p.get('margin_pct'):g}% overall accuracy at 95% confidence (Olofsson et al. 2014; "
                     f"{p.get('formula_n')} from the formula), at least {p.get('min_per_class', 50)} per class, "
                     f"the rest in proportion to class area. Accuracy is estimated from the labels with "
                     f"area-weighted (stratified) estimators.")
    if "mca" in procs and n.get("mca_weights"):
        goal = st_.get("mca_goal")
        L.append("- Multi-criteria analysis" + (f" ({goal})" if goal else "") + ": weighted linear combination; "
                 "each criterion scaled 0-1 between its 2nd and 98th percentile in the area; weights: "
                 + ", ".join(f"{CRITERIA.get(k, (k,))[0]} {w:.0%}" for k, w in n["mca_weights"].items())
                 + "; left out: " + (", ".join(n.get("mca_excluded", [])) or "none")
                 + ". Score classes: very low < 0.2, low 0.2-0.4, moderate 0.4-0.6, high 0.6-0.8, very high 0.8-1.")
    L += ["", "REFERENCES",
          "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
          "Olofsson, P., et al. (2014). Good practices for estimating area and assessing accuracy of land change. "
          "Remote Sensing of Environment, 148, 42-57.",
          "Xu, H. (2006). Modification of normalised difference water index (NDWI). International Journal of "
          "Remote Sensing, 27(14), 3025-3033.",
          "Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo.", ""]
    return "\n".join(L)


MCA_CLASSES = [("Very high", 0.8), ("High", 0.6), ("Moderate", 0.4), ("Low", 0.2), ("Very low", 0.0)]
MCA_COLORS = ["#d7191c", "#fdae61", "#ffffbf", "#a6d96a", "#1a9641"]   # low (red) .. high (green)


# ---------------------------------------------------------------- run a job

WDPA_URL = "https://services5.arcgis.com/Mj0hjvkNtV7NRhA7/arcgis/rest/services/WDPA_v0/FeatureServer/1/query"


def wdpa_geojson(site_id: int) -> str:
    """Boundary of one protected area from the WDPA (UNEP-WCMC public ArcGIS service), as GeoJSON in WGS 84."""
    import urllib.parse
    import urllib.request

    q = urllib.parse.urlencode({"where": f"site_id = {int(site_id)}", "outFields": "site_id,name", "outSR": 4326,
                                "returnGeometry": "true", "f": "geojson"})
    with urllib.request.urlopen(f"{WDPA_URL}?{q}", timeout=60) as r:
        return r.read().decode()


def load_job(path) -> tuple[dict, object]:
    import geopandas as gpd
    import yaml

    p = Path(path)
    job = yaml.safe_load(p.read_text())
    if not p.with_suffix(".geojson").exists() and job.get("wdpa_id"):
        p.with_suffix(".geojson").write_text(wdpa_geojson(int(job["wdpa_id"])))
    b = gpd.read_file(p.with_suffix(".geojson"))
    return job, b[b.geometry.notna()].dissolve()


def run(job_path, out_dir, log=print, catalog=None) -> dict:
    from rasterio.features import geometry_mask
    from scipy import ndimage as ndi

    from .s2 import site_grid_10m

    job, boundary = load_job(job_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    procs = [p for p in PROCESSES if p in set(job.get("processes", []))]
    years = sorted({int(y) for y in job.get("years", [])}) or [time.gmtime().tm_year - 1]
    if "change" in procs and len(years) < 2:
        procs.remove("change")
    if any(p in procs for p in ("accuracy", "change")) and "lulc" not in procs:
        procs.insert(1, "lulc")
    season = job.get("center", "12-15")             # month-day of the composite centre (dry season default)
    days = int(job.get("days", 45))
    steps = ["boundary"] + [f"imagery {y}" for y in years] + procs + ["report"]
    k = 0
    _status(out, "boundary", k, len(steps))
    from .s2 import utm_crs

    ha = float(boundary.to_crs(utm_crs(boundary)).area.sum() / 1e4)
    if ha > MAX_HA:
        raise RuntimeError(f"the area is {ha:,.0f} ha; the limit is {MAX_HA:,} ha")
    res = next(r for lim, r in RES_STEPS if ha <= lim)
    transform, shape, crs = site_grid_10m(boundary, res=res)
    inside = geometry_mask(list(boundary.to_crs(crs).geometry), out_shape=shape, transform=transform, invert=True)
    px = abs(transform.a * transform.e) / 1e4
    boundary.to_crs(4326).to_file(out / "boundary.geojson", driver="GeoJSON")
    b4 = boundary.to_crs(4326).total_bounds
    from rasterio.warp import transform_bounds

    gb = transform_bounds(crs, 4326, *_bounds(transform, shape))
    summary = {"id": job.get("id"), "title": job.get("title"), "area_ha": round(ha, 1), "years": years,
               "overlay_bounds": [[gb[1], gb[0]], [gb[3], gb[2]]],
               "processes": procs, "crs": str(crs), "bounds": [[float(b4[1]), float(b4[0])], [float(b4[3]), float(b4[2])]],
               "res_m": res, "outputs": {}, "numbers": {},
               "settings": {"center": season, "days": days, "max_cloud_pct": 80,
                            "boundary": f"WDPA site {job['wdpa_id']}" if job.get("wdpa_id") else "uploaded by the user",
                            "mca_goal": (job.get("mca") or {}).get("goal", "")},
               "created": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    cat = catalog or _catalog()
    comps, ixs = {}, {}
    for y in years:
        k += 1
        _status(out, f"Sentinel-2 imagery {y}", k, len(steps))
        comps[y] = composite(boundary, f"{y}-{season}", transform, shape, crs, days=days, log=log, catalog=cat)
        ixs[y] = indices(comps[y])
        summary["numbers"][f"scenes_{y}"] = comps[y]["scenes"]
        summary["numbers"][f"window_{y}"] = comps[y].get("window")
        summary["numbers"][f"dates_{y}"] = comps[y].get("dates")
        summary["numbers"][f"coverage_pct_{y}"] = round(100 * float(np.isfinite(comps[y]["B04"])[inside].mean()), 1)
    last = years[-1]

    def save(name, arr, nodata=None, rgba=None, label=None, legend=None):
        if arr.dtype == np.float32:      # 3 decimals are plenty for indices and scores; compresses far better
            arr = np.round(arr, 3)
        write_tif(out / f"{name}.tif", arr, transform, crs, nodata)
        if rgba is not None:
            png_overlay(out / f"{name}.png", rgba)
        summary["outputs"][name] = {"tif": f"{name}.tif", "png": f"{name}.png" if rgba is not None else None,
                                    "label": label or name, "legend": legend}

    ndvi_cols = ["#a50026", "#f46d43", "#fee08b", "#d9ef8b", "#66bd63", "#006837"]
    if "indices" in procs:
        k += 1
        _status(out, "indices", k, len(steps))
        for y in years:
            for key, (lo, hi, cols) in {"ndvi": (0, 0.8, ndvi_cols),
                                        "mndwi": (-0.6, 0.4, ["#f7fbff", "#6baed6", "#08306b"]),
                                        "ndbi": (-0.4, 0.2, ["#ffffcc", "#fd8d3c", "#800026"]),
                                        "bsi": (-0.3, 0.2, ["#ffffe5", "#ec7014", "#662506"])}.items():
                a = np.where(inside, ixs[y][key], np.nan).astype("float32")
                save(f"{key}_{y}", a, np.nan, ramp_rgba(a, inside, lo, hi, cols), f"{key.upper()} {y}",
                     {"min": lo, "max": hi, "colors": cols})
            v = ixs[y]["ndvi"][inside & np.isfinite(ixs[y]["ndvi"])]
            summary["numbers"][f"mean_ndvi_{y}"] = round(float(v.mean()), 3) if v.size else None

    labels = None
    cls = {}
    if "lulc" in procs:
        k += 1
        _status(out, "land cover classification", k, len(steps))
        labels = worldcover(boundary, transform, shape, crs, catalog=cat)
        for y in years:
            cls[y], agree = classify(feature_stack(comps[y], ixs[y]), labels, inside)
            save(f"lulc_{y}", np.where(inside, cls[y], 0).astype("uint8"), 0, class_rgba(cls[y], inside),
                 f"Land cover {y}", {LULC[c][0]: LULC[c][1] for c in sorted(set(np.unique(cls[y][inside])) - {0})})
            summary["numbers"][f"lulc_ha_{y}"] = {LULC[c][0]: round(float(((cls[y] == c) & inside).sum() * px), 1)
                                                 for c in sorted(set(np.unique(cls[y][inside])) - {0})}
            summary["numbers"][f"agreement_{y}"] = agree

    if "change" in procs:
        k += 1
        _status(out, "change", k, len(steps))
        a, b = cls[years[0]], cls[last]
        d = ixs[last]["ndvi"] - ixs[years[0]]["ndvi"]
        ok = inside & (a > 0) & (b > 0) & np.isfinite(d)
        shift = float(np.nanmedian(d[ok])) if ok.any() else 0.0
        real = np.abs(np.nan_to_num(d - shift)) >= CHANGE_NDVI
        changed = ok & (a != b) & real
        # last year's map keeps the first year's class where the image did not clearly change
        cls[last] = np.where(ok & ~changed, a, b).astype("uint8")
        b = cls[last]
        save(f"lulc_{last}", np.where(inside, b, 0).astype("uint8"), 0, class_rgba(b, inside), f"Land cover {last}",
             {LULC[c][0]: LULC[c][1] for c in sorted(set(np.unique(b[inside])) - {0})})
        summary["numbers"][f"lulc_ha_{last}"] = {LULC[c][0]: round(float(((b == c) & inside).sum() * px), 1)
                                                for c in sorted(set(np.unique(b[inside])) - {0})}
        ks = sorted(set(np.unique(a[ok])) | set(np.unique(b[ok])))
        mat = {LULC[i][0]: {LULC[j][0]: round(float((ok & (a == i) & (b == j)).sum() * px), 1) for j in ks} for i in ks}
        summary["numbers"]["transition_ha"] = {"from": years[0], "to": last, "matrix": mat}
        summary["numbers"]["changed_ha"] = round(float(changed.sum() * px), 1)
        summary["numbers"]["change_rule"] = {"ndvi_min": CHANGE_NDVI, "ndvi_shift": round(shift, 3)}
        dn = np.where(inside, d, np.nan).astype("float32")
        cols5 = ["#a50026", "#fdae61", "#ffffbf", "#a6d96a", "#006837"]
        save(f"ndvi_change_{years[0]}_{last}", dn, np.nan, ramp_rgba(dn, inside, -0.3, 0.3, cols5),
             f"NDVI change {years[0]} to {last}", {"min": -0.3, "max": 0.3, "colors": cols5})
        lc = np.where(changed, b, 0).astype("uint8")
        save(f"lulc_change_{years[0]}_{last}", lc, 0, class_rgba(lc, inside & changed),
             f"Land cover changed {years[0]} to {last} (new class shown)", None)

    if "accuracy" in procs:
        k += 1
        _status(out, "accuracy", k, len(steps))
        ok = inside & (cls[last] > 0)
        pix = {int(c): int((ok & (cls[last] == c)).sum()) for c in np.unique(cls[last][ok])}
        ua = (summary["numbers"].get(f"agreement_{last}") or {}).get("users_pct", {})
        exp = {c: ua[LULC[c][0]] / 100 for c in pix if LULC[c][0] in ua}
        margin = float((job.get("accuracy") or {}).get("margin_pct", DEFAULT_MARGIN_PCT))
        plan = sample_size(pix, exp, margin)
        pts, key = labelling_points(cls[last], inside, transform, crs, per_class=plan["by_class"])
        plan["by_class"] = {LULC[c][0]: v for c, v in plan["by_class"].items()}
        plan["min_per_class"] = MIN_PER_CLASS
        pts.to_csv(out / "points_to_label.csv", index=False)
        key.to_csv(out / "sample_key.csv", index=False)
        _kml(pts, out / "points_to_label.kml")
        summary["outputs"]["points_to_label"] = {"csv": "points_to_label.csv", "kml": "points_to_label.kml",
                                                 "year": last, "n": len(pts), "plan": plan}

    if "mca" in procs:
        k += 1
        _status(out, "multi-criteria analysis", k, len(steps))
        spec = job.get("mca", {}).get("criteria") or {c: {"weight": w, "direction": d}
                                                      for c, (_, d, w) in CRITERIA.items()}
        layers = {"ndvi": ixs[last]["ndvi"]}
        if any(c in spec for c in ("slope", "elevation")):
            el = dem(boundary, transform, shape, crs, catalog=cat)
            layers["elevation"] = el
            layers["slope"] = slope_deg(el, res)
        if labels is None and any(c in spec for c in ("dist_water", "dist_built")):
            labels = worldcover(boundary, transform, shape, crs, catalog=cat)
        lc = cls.get(last, labels)
        sources = {"dist_water": ixs[last]["mndwi"] > 0, "dist_built": np.zeros(shape, bool)}
        if lc is not None:            # land cover adds mapped water and built-up; MNDWI finds small water bodies
            sources["dist_water"] |= lc == 80
            sources["dist_built"] |= lc == 50
        for name, src in sources.items():
            src = np.nan_to_num(src).astype(bool)
            layers[name] = (ndi.distance_transform_edt(~src) * res).astype("float32") if src.any() else \
                np.full(shape, np.nan, "float32")
        excl_names = set(job.get("mca", {}).get("exclude", []))
        excluded = np.zeros(shape, bool)
        if lc is not None:
            for c, (n, _) in LULC.items():
                if n in excl_names:
                    excluded |= lc == c
        score, weights = mca(layers, spec, inside, excluded)
        save("mca_score", score, np.nan, ramp_rgba(score, inside & np.isfinite(score), 0, 1, MCA_COLORS),
             "Multi-criteria score (0 low to 1 high)", {"min": 0, "max": 1, "colors": MCA_COLORS})
        summary["numbers"]["mca_weights"] = weights
        summary["numbers"]["mca_directions"] = {c: spec[c].get("direction", CRITERIA.get(c, ("", "higher"))[1])
                                                for c in weights}
        summary["numbers"]["mca_excluded"] = sorted(excl_names)
        summary["numbers"]["mca_class_ha"] = {
            n: round(float((np.isfinite(score) & (score >= lo) & (score < (hi if hi else 1.01))).sum() * px), 1)
            for (n, lo), hi in zip(MCA_CLASSES, [None] + [x[1] for x in MCA_CLASSES[:-1]])}
        summary["numbers"]["mca_excluded_ha"] = round(float((inside & excluded).sum() * px), 1)
        for c, arr in layers.items():
            if c in spec and float(spec[c].get("weight", 0)) > 0:
                a = np.where(inside, arr, np.nan).astype("float32")
                save(f"criterion_{c}", a, np.nan)

    k += 1
    _status(out, "report", k, len(steps))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    try:
        report_pdf(out, summary)
        summary["outputs"]["report"] = {"pdf": "report.pdf"}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
    except Exception as e:
        log(f"report skipped: {type(e).__name__}: {e}")
    import zipfile

    (out / "METHODS.txt").write_text(methods_text(summary))
    with zipfile.ZipFile(out / f"{out.name}_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.suffix in (".tif", ".pdf", ".csv", ".kml", ".geojson") or f.name in ("summary.json", "METHODS.txt"):
                z.write(f, f.name)
    lay = out / "layers"
    lay.mkdir(exist_ok=True)
    for name, o in summary["outputs"].items():       # one GIS package per map: GeoTIFF + its methods
        if o.get("tif") and (out / o["tif"]).exists():
            with zipfile.ZipFile(lay / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
                z.write(out / o["tif"], o["tif"])
                z.writestr("METHODS.txt", methods_text(summary, name))
    _status(out, "done", len(steps), len(steps), state="done")
    return summary


def _bounds(transform, shape):
    h, w = shape
    x0, y1 = transform * (0, 0)
    x1, y0 = transform * (w, h)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _kml(pts, path):
    pm = "\n".join(f"<Placemark><name>{r.point_id}</name><Point><coordinates>{r.lon},{r.lat},0</coordinates>"
                   f"</Point></Placemark>" for r in pts.itertuples())
    Path(path).write_text('<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2">'
                          f"<Document><name>Points to label</name>\n{pm}\n</Document></kml>\n")


def report_pdf(out: Path, summary: dict):
    """One PDF with every map that has a picture and the main numbers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image

    with PdfPages(out / "report.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        lines = [summary.get("title") or "Image analysis", "", f"Area: {summary['area_ha']:,} ha",
                 f"Years: {', '.join(map(str, summary['years']))}", "Processes: " + ", ".join(summary["processes"]), ""]
        n = summary["numbers"]
        for y in summary["years"]:
            if f"agreement_{y}" in n:
                a = n[f"agreement_{y}"]
                lines.append(f"Land cover {y}: agreement with ESA WorldCover {a['overall_pct']}% (kappa {a['kappa']})")
            if f"lulc_ha_{y}" in n:
                lines += [f"   {c}: {v} ha" for c, v in n[f"lulc_ha_{y}"].items()]
        if "mca_class_ha" in n:
            lines += ["", "Multi-criteria analysis (ha): " + ", ".join(f"{c} {v}" for c, v in n["mca_class_ha"].items()),
                      "Weights: " + ", ".join(f"{c} {w}" for c, w in n["mca_weights"].items())]
        fig.text(0.08, 0.95, "\n".join(lines), va="top", fontsize=10, family="DejaVu Sans")
        pdf.savefig(fig)
        plt.close(fig)
        import textwrap

        wrapped = []
        for ln in methods_text(summary).split("\n"):
            wrapped += textwrap.wrap(ln, 100, subsequent_indent="  ") or [""]
        for i in range(0, len(wrapped), 62):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.07, 0.96, ("METHODS\n\n" if i == 0 else "") + "\n".join(wrapped[i:i + 62]), va="top",
                     fontsize=8.5, family="DejaVu Sans")
            pdf.savefig(fig)
            plt.close(fig)
        for name, o in summary["outputs"].items():
            if not o.get("png"):
                continue
            fig, ax = plt.subplots(figsize=(8.27, 8.27))
            ax.imshow(Image.open(out / o["png"]))
            ax.set_axis_off()
            ax.set_title(o["label"], loc="left")
            if o.get("legend") and "min" not in o["legend"]:
                from matplotlib.patches import Patch

                ax.legend(handles=[Patch(color=c, label=l) for l, c in o["legend"].items()], loc="upper left",
                          bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def main(argv=None):
    import argparse
    import traceback

    ap = argparse.ArgumentParser(description="run pending image analysis jobs")
    ap.add_argument("jobs", nargs="+", help="analysis_jobs/<id>.yaml files")
    ap.add_argument("--results", default="results/analysis")
    a = ap.parse_args(argv)
    status = 0
    for j in a.jobs:
        jid = Path(j).stem
        out = Path(a.results) / jid
        if (out / "summary.json").exists() and json.loads((out / "status.json").read_text()).get("state") == "done":
            continue
        out.mkdir(parents=True, exist_ok=True)
        try:
            run(j, out)
        except Exception as e:
            traceback.print_exc()
            _status(out, "failed", 0, 1, state="failed", error=f"{type(e).__name__}: {e}")
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
