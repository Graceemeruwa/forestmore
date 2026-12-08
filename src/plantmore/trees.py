"""Tree and shrub crown detection with DeepForest (pre-trained RGB tree detector).

Runs on the 10 cm RGB layer (the resolution DeepForest was trained on).
Output is one row per detected crown with its confidence score, so the app can
filter by confidence.

Reliability: in dry-season flights it picks out individual green crowns on bare
or brown ground well. In wet-season flights green undergrowth looks like crowns
and counts are not reliable. Counts are uncalibrated until checked against
hand-counted plots. Very small seedlings (crowns under ~50 cm) are often missed.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

CSV_COLUMNS = ["x", "y", "lon", "lat", "score", "crown_w_m", "crown_h_m", "crown_area_m2"]


def load_model():
    """DeepForest tree model, without downloading unused ImageNet backbone weights.

    The Hugging Face checkpoint replaces every weight, so the backbone is built empty.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import functools

    import torchvision.models.detection as det

    if not getattr(det.retinanet_resnet50_fpn, "_plantmore_patched", False):
        patched = functools.partial(det.retinanet_resnet50_fpn, weights_backbone=None)
        patched._plantmore_patched = True
        det.retinanet_resnet50_fpn = patched
    from deepforest import main

    model = main.deepforest()
    model.load_model(model_name="weecology/deepforest-tree", revision="main")
    return model


def boxes_to_table(boxes, transform, crs: str):
    """Pixel boxes (xmin, ymin, xmax, ymax, score) -> crown table in map units."""
    import pandas as pd
    from pyproj import Transformer

    if boxes is None or len(boxes) == 0:
        return pd.DataFrame(columns=CSV_COLUMNS)
    b = boxes
    cx = (b["xmin"].to_numpy(float) + b["xmax"].to_numpy(float)) / 2
    cy = (b["ymin"].to_numpy(float) + b["ymax"].to_numpy(float)) / 2
    x = transform.c + cx * transform.a + cy * transform.b
    y = transform.f + cx * transform.d + cy * transform.e
    w = (b["xmax"].to_numpy(float) - b["xmin"].to_numpy(float)) * abs(transform.a)
    h = (b["ymax"].to_numpy(float) - b["ymin"].to_numpy(float)) * abs(transform.e)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    df = pd.DataFrame({
        "x": np.round(x, 2), "y": np.round(y, 2), "lon": np.round(lon, 7), "lat": np.round(lat, 7),
        "score": np.round(b["score"].to_numpy(float), 3),
        "crown_w_m": np.round(w, 2), "crown_h_m": np.round(h, 2),
        "crown_area_m2": np.round(np.pi * w * h / 4, 2),  # ellipse inside the box
    })
    return df[CSV_COLUMNS]


def detect_trees(rgb_path, out_csv, model=None, patch_size: int = 400, patch_overlap: float = 0.15,
                 min_score: float = 0.1):
    """Detect crowns on a tiled RGB GeoTIFF and write a CSV. Returns the table."""
    import rasterio

    with rasterio.open(rgb_path) as src:
        transform, crs = src.transform, str(src.crs)
        if not src.profile.get("tiled"):
            raise ValueError(f"{rgb_path} must be a tiled GeoTIFF")
    model = model or load_model()
    model.model.score_thresh = min_score
    boxes = model.predict_tile(path=str(rgb_path), patch_size=patch_size, patch_overlap=patch_overlap,
                               dataloader_strategy="window")
    table = boxes_to_table(boxes, transform, crs)
    table = table[table["score"] >= min_score].reset_index(drop=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    return table


def tree_tops_chm(chm, transform, min_height_m: float = 1.5, min_distance_px: int = 5):
    """Tree tops as local maxima on a canopy height model (needs DSM - DTM)."""
    from skimage.feature import peak_local_max

    peaks = peak_local_max(np.nan_to_num(chm), min_distance=min_distance_px, threshold_abs=min_height_m)
    xs = transform.c + (peaks[:, 1] + 0.5) * transform.a
    ys = transform.f + (peaks[:, 0] + 0.5) * transform.e
    heights = chm[peaks[:, 0], peaks[:, 1]]
    return list(zip(xs, ys, heights))
