"""Young trees and seedlings: small, compact green crowns on open ground.

Works on the original orthomosaic at full detail (3-4 cm), tile by tile:
green pixels (Excess Green above a threshold) are grouped into patches, and a
patch is kept as a young plant when it is
    - between `min_area_m2` and `max_area_m2` (about 45 cm to 2.3 m across),
    - compact (solidity >= `min_solidity`, i.e. a round crown, not a straggly weed patch),
    - strongly green (mean Excess Green >= `min_green`).

Reliable in dry-season flights, when seedlings stand out on brown ground. In
wet-season flights everything is green, patches merge and counts drop to near
zero, so wet-season results are not used. Weeds of similar size and shape can be
counted, and plants touching larger vegetation are missed.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

CSV_COLUMNS = ["x", "y", "lon", "lat", "crown_area_m2", "crown_diameter_m", "greenness"]


def find_in_array(rgb: np.ndarray, valid: np.ndarray, res: float, exg_threshold: float = 0.08,
                  min_area_m2: float = 0.15, max_area_m2: float = 4.0, min_solidity: float = 0.8,
                  min_green: float = 0.12) -> list[tuple[float, float, float, float]]:
    """Young plants in one RGB tile. Returns (row, col, area_m2, mean_exg) per plant (pixel units)."""
    from scipy import ndimage as ndi
    from skimage.measure import label, regionprops

    r, g, b = (rgb[i].astype("float32") for i in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        exg = (2 * g - r - b) / (r + g + b)
    exg[~valid | ~np.isfinite(exg)] = -1
    k = max(1, int(round(0.06 / res)))
    mask = ndi.binary_fill_holes(ndi.binary_opening(exg > exg_threshold, iterations=k))
    out = []
    px_area = res * res
    for p in regionprops(label(mask), intensity_image=exg):
        a = p.area * px_area
        if a < min_area_m2 or a > max_area_m2 or p.solidity < min_solidity:
            continue
        if p.intensity_mean < min_green:
            continue
        row, col = p.centroid
        out.append((row, col, a, float(p.intensity_mean)))
    return out


def detect_seedlings(src_path, out_csv, res: float = 0.03, tile_px: int = 2048, overlap_m: float = 3.0,
                     **kw):
    """Run over a whole orthomosaic. Writes a CSV and returns the table."""
    import pandas as pd
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.windows import Window

    with rasterio.open(src_path) as src:
        src_res = abs(src.transform.a)
        res = max(res, src_res)
        f = res / src_res
        W, H = math.floor(src.width / f), math.floor(src.height / f)
        a_idx = next((i for i, c in enumerate(src.colorinterp, 1) if c == ColorInterp.alpha), None)
        t = src.transform
        crs = str(src.crs)
        ov = int(math.ceil(overlap_m / res))
        rows = []
        for r0 in range(0, H, tile_px):
            for c0 in range(0, W, tile_px):
                # read tile plus overlap, keep plants whose centre falls in the core
                rr0, cc0 = max(0, r0 - ov), max(0, c0 - ov)
                rr1, cc1 = min(H, r0 + tile_px + ov), min(W, c0 + tile_px + ov)
                h, w = rr1 - rr0, cc1 - cc0
                win = Window(cc0 * f, rr0 * f, w * f, h * f)
                rgb = src.read([1, 2, 3], window=win, out_shape=(3, h, w), resampling=Resampling.average)
                if a_idx:
                    valid = src.read(a_idx, window=win, out_shape=(h, w), resampling=Resampling.nearest) > 0
                else:
                    valid = ~((rgb == 0).all(0) | (rgb == 255).all(0))
                if not valid.any():
                    continue
                for row, col, area, green in find_in_array(rgb, valid, res, **kw):
                    R, C = rr0 + row, cc0 + col
                    if not (r0 <= R < r0 + tile_px and c0 <= C < c0 + tile_px):
                        continue
                    x = t.c + (C + 0.5) * f * t.a
                    y = t.f + (R + 0.5) * f * t.e
                    rows.append((x, y, area, green))
    if rows:
        arr = np.array(rows)
        lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(arr[:, 0], arr[:, 1])
        df = pd.DataFrame({
            "x": np.round(arr[:, 0], 2), "y": np.round(arr[:, 1], 2),
            "lon": np.round(lon, 7), "lat": np.round(lat, 7),
            "crown_area_m2": np.round(arr[:, 2], 3),
            "crown_diameter_m": np.round(2 * np.sqrt(arr[:, 2] / np.pi), 2),
            "greenness": np.round(arr[:, 3], 3),
        })
    else:
        df = pd.DataFrame(columns=CSV_COLUMNS)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df[CSV_COLUMNS].to_csv(out_csv, index=False)
    return df[CSV_COLUMNS]
