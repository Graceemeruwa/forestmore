"""Turn grid layers into image overlays for a web map (Leaflet / folium).

Layers on the UTM grid are reprojected to EPSG:4326 and encoded as PNG/WebP
data URLs with transparency, plus their [[south, west], [north, east]] bounds.
"""

from __future__ import annotations

import base64
import io

import numpy as np

# colours (RGBA)
GREEN = (34, 139, 34, 210)
OPEN = (214, 185, 140, 170)
WATER = (30, 120, 230, 200)
PLANTABLE = (255, 196, 0, 200)
GAIN = (40, 170, 60, 230)
LOSS = (220, 50, 40, 230)
STABLE_GREEN = (150, 200, 150, 120)
STABLE_OPEN = (230, 220, 200, 90)


def to_4326(arr: np.ndarray, grid, resampling="nearest"):
    """Reproject (h, w) or (b, h, w) array from the grid to EPSG:4326. Returns (array, bounds)."""
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject

    a = arr if arr.ndim == 3 else arr[None]
    h, w = a.shape[1:]
    left, bottom, right, top = grid.bounds
    dst_t, dw, dh = calculate_default_transform(grid.crs, "EPSG:4326", w, h, left, bottom, right, top)
    is_float = np.issubdtype(a.dtype, np.floating)
    fill = np.nan if is_float else 0
    out = np.full((a.shape[0], dh, dw), fill, dtype=a.dtype)
    for i in range(a.shape[0]):
        reproject(a[i], out[i], src_transform=grid.transform, src_crs=grid.crs, src_nodata=fill,
                  dst_transform=dst_t, dst_crs="EPSG:4326", dst_nodata=fill,
                  resampling=getattr(Resampling, resampling))
    west, north = dst_t.c, dst_t.f
    east, south = west + dw * dst_t.a, north + dh * dst_t.e
    bounds = [[south, west], [north, east]]
    return (out if arr.ndim == 3 else out[0]), bounds


def encode(rgba: np.ndarray, fmt: str = "PNG", quality: int = 80, max_px: int = 2400) -> str:
    from PIL import Image

    im = Image.fromarray(rgba, "RGBA")
    if max(im.size) > max_px:
        s = max_px / max(im.size)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "WEBP":
        im.save(buf, "WEBP", quality=quality, method=4)
        mime = "image/webp"
    else:
        im.save(buf, "PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def mask_overlay(mask: np.ndarray, grid, colour) -> tuple[str, list]:
    m, bounds = to_4326(mask.astype("uint8"), grid)
    rgba = np.zeros(m.shape + (4,), "uint8")
    rgba[m == 1] = colour
    return encode(rgba), bounds


def classes_overlay(classes: np.ndarray, grid, colours: dict) -> tuple[str, list]:
    """classes: uint8 codes; colours: code -> RGBA. Codes not in colours are transparent."""
    c, bounds = to_4326(classes.astype("uint8"), grid)
    rgba = np.zeros(c.shape + (4,), "uint8")
    for code, col in colours.items():
        rgba[c == code] = col
    return encode(rgba), bounds


def cover_overlay(cover_pct: np.ndarray, grid) -> tuple[str, list]:
    """Green cover % (0-100, NaN no data) as brown-to-green shading."""
    c, bounds = to_4326(cover_pct.astype("float32"), grid)
    rgba = np.zeros(c.shape + (4,), "uint8")
    ok = np.isfinite(c)
    f = np.clip(c[ok] / 100.0, 0, 1)[:, None]
    lo = np.array(OPEN[:3], float)
    hi = np.array(GREEN[:3], float)
    rgba[ok, :3] = (lo + (hi - lo) * f).astype("uint8")
    rgba[ok, 3] = 190
    return encode(rgba), bounds


def rgb_overlay(rgb: np.ndarray, grid) -> tuple[str, list]:
    """RGB float array (3, h, w) with NaN outside the image."""
    r, bounds = to_4326(rgb.astype("float32"), grid, resampling="bilinear")
    ok = np.isfinite(r).all(axis=0)
    rgba = np.zeros(r.shape[1:] + (4,), "uint8")
    rgba[..., :3] = np.clip(np.nan_to_num(r), 0, 255).astype("uint8").transpose(1, 2, 0)
    rgba[ok, 3] = 255
    return encode(rgba, "WEBP", quality=82), bounds


# colour ramps as (position 0-1, (r, g, b)) stops
NDVI_RAMP = [(0.0, (165, 0, 38)), (0.25, (244, 109, 67)), (0.5, (254, 224, 139)), (0.75, (102, 189, 99)),
             (1.0, (0, 104, 55))]
CHANGE_RAMP = [(0.0, (202, 0, 32)), (0.5, (254, 224, 139)), (1.0, (0, 136, 55))]   # red, pale yellow, green
HEIGHT_RAMP = [(0.0, (255, 255, 204)), (0.25, (194, 230, 153)), (0.5, (120, 198, 121)), (0.75, (49, 163, 84)),
               (1.0, (0, 69, 41))]


def ramp_colours(values: np.ndarray, ramp, vmin: float, vmax: float) -> np.ndarray:
    """Map values to RGB (n, 3) uint8 by linear interpolation between ramp stops."""
    t = np.clip((np.asarray(values, float) - vmin) / (vmax - vmin), 0, 1)
    pos = np.array([p for p, _ in ramp])
    cols = np.array([c for _, c in ramp], float)
    return np.stack([np.interp(t, pos, cols[:, i]) for i in range(3)], axis=-1).astype("uint8")


def ramp_overlay(arr: np.ndarray, grid, ramp, vmin: float, vmax: float, alpha: int = 215,
                 hide_below: float | None = None) -> tuple[str, list]:
    """Continuous layer (NaN = transparent) shaded with a colour ramp. Values below hide_below are transparent."""
    a, bounds = to_4326(arr.astype("float32"), grid)
    ok = np.isfinite(a)
    if hide_below is not None:
        ok &= a >= hide_below
    rgba = np.zeros(a.shape + (4,), "uint8")
    rgba[ok, :3] = ramp_colours(a[ok], ramp, vmin, vmax)
    rgba[ok, 3] = alpha
    return encode(rgba), bounds


def ramp_css(ramp) -> str:
    """CSS linear-gradient for a legend bar."""
    return "linear-gradient(to right, " + ", ".join(f"rgb{c} {p * 100:.0f}%" for p, c in ramp) + ")"


def fill_gaps(arr, inside, max_px: int = 2):
    """For display: fill empty pixels inside the site (no clear satellite look) from the nearest pixel with a value,
    up to `max_px` pixels away. Water and pixels outside stay empty. Figures are computed before this."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    a = np.array(arr, dtype="float32", copy=True)
    gap = ~np.isfinite(a) & inside
    if not gap.any() or not np.isfinite(a).any():
        return a
    dist, (iy, ix) = distance_transform_edt(~np.isfinite(a), return_indices=True)
    fill = gap & (dist <= max_px)
    a[fill] = a[iy[fill], ix[fill]]
    return a


def fill_classes(cls, inside, nodata: int = 255, max_px: int = 10):
    """For display: give empty cells inside the site the class of the nearest classified cell, up to `max_px`
    cells away, so the map has no holes. Areas are computed before this."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    c = np.array(cls, copy=True)
    gap = (c == nodata) & inside
    if not gap.any() or (c != nodata).sum() == 0:
        return c
    dist, (iy, ix) = distance_transform_edt(c == nodata, return_indices=True)
    fill = gap & (dist <= max_px)
    c[fill] = c[iy[fill], ix[fill]]
    return c
