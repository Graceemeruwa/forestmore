"""Prepare a flight: reproject, clip to the site boundary, align to the reference."""

from __future__ import annotations

from pathlib import Path


def clip_to_site(src_path: str | Path, site, out_path: str | Path, target_crs="EPSG:32631"):
    """Reproject an orthomosaic to the site CRS and clip it to the boundary.

    Writes a tiled, compressed GeoTIFF suitable for windowed (tile-by-tile) reading.
    """
    import rasterio
    from rasterio.mask import mask
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    out_path = Path(out_path)
    tmp = out_path.with_suffix(".reproj.tif")

    with rasterio.open(src_path) as src:
        if src.crs is None:
            raise ValueError(f"{src_path} has no coordinate system")
        transform, w, h = calculate_default_transform(src.crs, target_crs, src.width, src.height, *src.bounds)
        profile = src.profile | {
            "crs": target_crs, "transform": transform, "width": w, "height": h,
            "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate",
            "BIGTIFF": "IF_SAFER",
        }
        with rasterio.open(tmp, "w", **profile) as dst:
            for i in range(1, src.count + 1):
                reproject(rasterio.band(src, i), rasterio.band(dst, i), resampling=Resampling.bilinear)

    with rasterio.open(tmp) as src:
        data, transform = mask(src, site.geometry, crop=True)
        profile = src.profile | {"transform": transform, "height": data.shape[1], "width": data.shape[2]}
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data)
    tmp.unlink(missing_ok=True)
    return out_path


def align_to_reference(moving_path, reference_path, out_path):
    """Co-register a flight to the reference flight (target error under 1 m).

    TODO: implement after inspecting sample imagery. Planned approach: feature
    matching (ORB/SIFT) on downsampled greyscale, RANSAC affine, check residuals
    on independent tie points, then resample. Returns the residual error in metres.
    """
    raise NotImplementedError("alignment is finished after the sample imagery check")
