"""Tree detection and crowns.

RGB only: DeepForest (pre-trained tree crown detector) run tile by tile.
With a DSM: local-maxima tree tops on the canopy height model, which is better
for counting and gives heights.

Accuracy depends on ground resolution: young seedlings with small crowns need
a few cm per pixel. Results are checked against hand-counted plots.
"""

from __future__ import annotations


def detect_trees_rgb(ortho_path, patch_size: int = 400, score_threshold: float = 0.3):
    """Return a GeoDataFrame of tree crown boxes with confidence scores.

    TODO: finish after the sample imagery check (patch size depends on resolution).
    """
    try:
        from deepforest import main as df_main
    except ImportError as e:
        raise ImportError("install with: pip install -e '.[trees]'") from e

    model = df_main.deepforest()
    model.load_model("weecology/deepforest-tree")
    boxes = model.predict_tile(path=str(ortho_path), patch_size=patch_size, patch_overlap=0.15)
    if boxes is None or len(boxes) == 0:
        return boxes
    return boxes[boxes["score"] >= score_threshold]


def tree_tops_chm(chm, transform, min_height_m: float = 1.5, min_distance_px: int = 5):
    """Tree tops as local maxima on a canopy height model (needs DSM - DTM)."""
    import numpy as np
    from skimage.feature import peak_local_max

    peaks = peak_local_max(np.nan_to_num(chm), min_distance=min_distance_px, threshold_abs=min_height_m)
    xs, ys = transform * (peaks[:, 1] + 0.5, peaks[:, 0] + 0.5)
    heights = chm[peaks[:, 0], peaks[:, 1]]
    return list(zip(xs, ys, heights))
