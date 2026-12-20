"""Random Forest land-cover classification of the drone images (vegetation, no vegetation, water).

Inputs per 0.5 m cell, from the drone RGB image: red, green, blue, brightness, Excess Green (ExG), blue share,
green/red ratio, and the 5 m mean and spread of ExG and brightness. One Random Forest (500 trees) per flight is
trained on the labelled reference points (accuracy/<site>/labels_with_map_class.csv) and applied to every cell.
Accuracy is estimated by 5-fold spatial cross-validation (100 m blocks, 10 repeats), area-weighted by the
stratified sample design (Olofsson et al. 2014).

Output per flight: <flight>/veg_class_rf.tif, uint8, 0 no vegetation, 1 vegetation, 2 water, 255 no data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CLASSES = ["No vegetation", "Vegetation", "Water"]
CODE = {c: i for i, c in enumerate(CLASSES)}
FEATURES = ["red", "green", "blue", "brightness", "exg", "exg_mean_5m", "exg_sd_5m", "bright_sd_5m",
            "blue_share", "green_red_ratio"]
RF_FILE = "veg_class_rf.tif"
N_TREES = 500
WINDOW_PX = 10     # 10 cells of 0.5 m = 5 m
BLOCK_M = 100      # spatial cross-validation blocks
FOLDS, REPEATS = 5, 10


def features(flight_dir) -> tuple[np.ndarray, np.ndarray, object, object]:
    """(stack [n_features, rows, cols], valid mask, transform, crs) on the flight's 0.5 m greenness grid."""
    import rasterio
    from rasterio.warp import Resampling, reproject
    from scipy import ndimage as ndi

    fd = Path(flight_dir)
    with rasterio.open(fd / "greenness_exg_app.tif") as s:
        exg_app = s.read(1)
        nd, tr, crs, shape = s.nodata, s.transform, s.crs, s.shape
    valid = exg_app != nd
    rgb = np.zeros((3,) + shape, "float32")
    with rasterio.open(fd / "rgb_display.tif") as s:
        for b in range(3):
            reproject(s.read(b + 1).astype("float32"), rgb[b], src_transform=s.transform, src_crs=s.crs,
                      dst_transform=tr, dst_crs=crs, resampling=Resampling.average)
    r, g, b = rgb / 255.0
    tot = r + g + b + 1e-6
    rn, gn, bn = r / tot, g / tot, b / tot
    exg = 2 * gn - rn - bn
    bright = tot / 3

    def mean(a):
        return ndi.uniform_filter(np.where(np.isfinite(a), a, 0), WINDOW_PX)

    def sd(a):
        m = mean(a)
        return np.sqrt(np.maximum(mean(np.where(np.isfinite(a), a, 0) ** 2) - m ** 2, 0))

    f = {"red": r, "green": g, "blue": b, "brightness": bright, "exg": exg, "exg_mean_5m": mean(exg),
         "exg_sd_5m": sd(exg), "bright_sd_5m": sd(bright), "blue_share": bn, "green_red_ratio": g / (r + 1e-3)}
    stack = np.stack([f[k] for k in FEATURES]).astype("float32")
    valid &= rgb.sum(0) > 0
    return stack, valid, tr, crs


def sample(stack, valid, tr, xy) -> np.ndarray:
    """Feature rows at points (x, y in the grid CRS); NaN where there is no image."""
    out = np.full((len(xy), stack.shape[0]), np.nan, "float32")
    inv = ~tr
    for i, (x, y) in enumerate(xy):
        c, r = inv * (x, y)
        r, c = int(r), int(c)
        if 0 <= r < valid.shape[0] and 0 <= c < valid.shape[1] and valid[r, c]:
            out[i] = stack[:, r, c]
    return out


def model(X, y, seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(N_TREES, random_state=seed, n_jobs=-1).fit(X, y)


def training_points(labels_csv, flight: str, stack, valid, tr):
    import pandas as pd

    lab = pd.read_csv(labels_csv)
    d = lab[lab.flight == flight].reset_index(drop=True)
    X = sample(stack, valid, tr, d[["x", "y"]].to_numpy())
    ok = np.isfinite(X).all(axis=1)
    return d[ok].reset_index(drop=True), X[ok]


def classify(stack, valid, m) -> np.ndarray:
    flat = stack.reshape(stack.shape[0], -1).T
    v = valid.ravel()
    out = np.full(v.size, 255, np.uint8)
    if v.any():
        out[v] = np.array([CODE[c] for c in m.predict(flat[v])], np.uint8)
    return out.reshape(valid.shape)


def rf_maps(results_dir, labels_csv, flights=None) -> dict:
    """Train one model per labelled flight and write <flight>/veg_class_rf.tif. Returns cells per class."""
    import rasterio

    d = Path(results_dir)
    import pandas as pd

    labelled = sorted(pd.read_csv(labels_csv).flight.astype(str).unique())
    done = {}
    for f in flights or labelled:
        if f not in labelled or not (d / f / "rgb_display.tif").exists():
            continue
        stack, valid, tr, crs = features(d / f)
        pts, X = training_points(labels_csv, f, stack, valid, tr)
        cls = classify(stack, valid, model(X, pts.reference_class.to_numpy()))
        prof = dict(driver="GTiff", height=cls.shape[0], width=cls.shape[1], count=1, dtype="uint8", crs=crs,
                    transform=tr, nodata=255, compress="deflate")
        with rasterio.open(d / f / RF_FILE, "w", **prof) as o:
            o.write(cls, 1)
        done[f] = {c: int((cls == i).sum()) for c, i in CODE.items()}
    return done


def _stratified_oa(d, pred, weights) -> tuple[float, float]:
    """Overall accuracy and its 95% half-width for a stratified sample (strata = d.map_class)."""
    oa = var = 0.0
    for h, w in weights.items():
        m = (d.map_class == h).to_numpy()
        if not m.any():
            continue
        hit = (pred[m] == d.reference_class.to_numpy()[m]).astype(float)
        oa += w * hit.mean()
        if m.sum() > 1:
            var += w ** 2 * hit.var(ddof=1) / m.sum()
    return oa, 1.96 * np.sqrt(var)


def cross_validate(results_dir, labels_csv, strata_areas: dict) -> "pd.DataFrame":
    """5-fold spatial cross-validation (100 m blocks, 10 repeats) of the per-flight Random Forest.

    strata_areas: {flight: {class: mapped area (ha) of that stratum}} from the sample design.
    Returns one row per flight and class plus an Overall row."""
    import pandas as pd
    from sklearn.metrics import cohen_kappa_score

    rows = []
    for f, areas in strata_areas.items():
        stack, valid, tr, _ = features(Path(results_dir) / f)
        d, X = training_points(labels_csv, f, stack, valid, tr)
        y = d.reference_class.to_numpy()
        block = (d.x // BLOCK_M).astype(int).astype(str) + "_" + (d.y // BLOCK_M).astype(int).astype(str)
        blocks = block.unique()
        tot = sum(areas.values())
        w = {k: v / tot for k, v in areas.items()}
        oas, cis, kaps, preds = [], [], [], []
        for rep in range(REPEATS):
            fold = dict(zip(blocks, np.random.default_rng(rep).permutation(len(blocks)) % FOLDS))
            fo = block.map(fold).to_numpy()
            p = np.empty(len(d), object)
            for k in range(FOLDS):
                p[fo == k] = model(X[fo != k], y[fo != k], seed=rep).predict(X[fo == k])
            oa, ci = _stratified_oa(d, p, w)
            oas.append(oa); cis.append(ci); kaps.append(cohen_kappa_score(y, p)); preds.append(p)
        for c in ["Vegetation", "No vegetation", "Water"]:
            ua = np.mean([((p == c) & (y == c)).sum() / max((p == c).sum(), 1) for p in preds])
            pa = np.mean([((p == c) & (y == c)).sum() / max((y == c).sum(), 1) for p in preds])
            rows.append({"Flight": f, "Class": c, "User's accuracy (%)": round(100 * ua, 1),
                         "Producer's accuracy (%)": round(100 * pa, 1), "Overall accuracy (%)": None,
                         "± 95%": None, "Kappa": None})
        rows.append({"Flight": f, "Class": "Overall", "User's accuracy (%)": None, "Producer's accuracy (%)": None,
                     "Overall accuracy (%)": round(100 * float(np.mean(oas)), 1), "± 95%": round(100 * cis[0], 1),
                     "Kappa": round(float(np.mean(kaps)), 2)})
    return pd.DataFrame(rows)
