"""Process one orthomosaic into analysis products.

Reads the orthomosaic in horizontal strips at a coarser working resolution
(default 10 cm), so multi-GB files run in a few hundred MB of memory.

Products written to <out_dir>/<name>/:
    greenness_exg.tif   Excess Green x 1000 (int16, nodata -32768)
    green_cover.tif     1 = green vegetation, 0 = not green, 255 = no data
    rgb_display.tif     lighter RGB layer for the web map (COG, JPEG)
    footprint.geojson   outline of the area the flight covers
    summary.json        headline figures

Green cover is green vegetation of any kind (trees, shrubs, grass, crops),
not tree canopy only. Separating trees needs tree detection or height data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EXG_GREEN_THRESHOLD = 0.05
EXG_SCALE = 1000
EXG_NODATA = -32768


def _valid_mask(bands: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    """Pixels with real image data.

    Uses the alpha band when present; otherwise treats pure black and pure
    white pixels (the usual fill colours) as no data.
    """
    if alpha is not None:
        return alpha > 0
    allzero = (bands == 0).all(axis=0)
    allwhite = (bands == 255).all(axis=0)
    return ~(allzero | allwhite)


def _exg(bands: np.ndarray) -> np.ndarray:
    r, g, b = (bands[i].astype("float32") for i in range(3))
    total = r + g + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (2 * g - r - b) / total
    out[~np.isfinite(out)] = np.nan
    return out


def _alpha_index(src) -> int | None:
    from rasterio.enums import ColorInterp

    for i, ci in enumerate(src.colorinterp, start=1):
        if ci == ColorInterp.alpha:
            return i
    return None


def _strips(height: int, strip: int):
    for row in range(0, height, strip):
        yield row, min(strip, height - row)


def process_flight(
    src_path: str | Path,
    out_dir: str | Path,
    name: str,
    res: float = 0.10,
    display_res: float = 0.25,
    strip_rows: int = 1024,
    green_threshold: float = EXG_GREEN_THRESHOLD,
    write_rgb: bool = False,
) -> dict:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.windows import Window

    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    with rasterio.open(src_path) as src:
        if src.crs is None:
            raise ValueError(f"{src_path}: no coordinate system")
        if not src.crs.is_projected:
            raise ValueError(f"{src_path}: needs a projected CRS in metres, got {src.crs}")
        if src.count < 3:
            raise ValueError(f"{src_path}: needs at least 3 bands (RGB), has {src.count}")
        a_idx = _alpha_index(src)
        src_res = abs(src.transform.a)
        res = max(res, src_res)  # never upsample
        scale = res / src_res
        width = max(1, math.floor(src.width / scale))
        height = max(1, math.floor(src.height / scale))
        transform = src.transform @ Affine.scale(src.width / width, src.height / height)
        px_area_m2 = abs(transform.a * transform.e)

        base = {
            "driver": "GTiff", "width": width, "height": height, "count": 1,
            "crs": src.crs, "transform": transform, "tiled": True,
            "blockxsize": 256, "blockysize": 256, "compress": "deflate",
        }
        exg_prof = base | {"dtype": "int16", "nodata": EXG_NODATA, "predictor": 2}
        cov_prof = base | {"dtype": "uint8", "nodata": 255}
        rgb_prof = base | {"count": 3, "dtype": "uint8", "compress": "jpeg", "jpeg_quality": 90,
                           "photometric": "YCbCr"}

        hist_edges = np.linspace(-1, 2, 601)
        hist = np.zeros(len(hist_edges) - 1, dtype="int64")
        n_valid = n_green = 0
        exg_sum = 0.0
        valid_coarse_rows = []

        with rasterio.open(out / "greenness_exg.tif", "w", **exg_prof) as exg_dst, \
             rasterio.open(out / "green_cover.tif", "w", **cov_prof) as cov_dst, \
             (rasterio.open(out / "rgb_work.tif", "w", **rgb_prof) if write_rgb else _Null()) as rgb_dst:
            for row, nrows in _strips(height, strip_rows):
                src_row = row * src.height / height
                src_rows = nrows * src.height / height
                win = Window(0, src_row, src.width, src_rows)
                bands = src.read([1, 2, 3], window=win, out_shape=(3, nrows, width),
                                 resampling=Resampling.average)
                alpha = None
                if a_idx:
                    alpha = src.read(a_idx, window=win, out_shape=(nrows, width),
                                     resampling=Resampling.nearest)
                valid = _valid_mask(bands, alpha)
                exg = _exg(bands)
                valid &= np.isfinite(exg)
                green = valid & (exg > green_threshold)

                exg_i = np.full(exg.shape, EXG_NODATA, dtype="int16")
                exg_i[valid] = np.clip(np.round(exg[valid] * EXG_SCALE), -32767, 32767)
                cov = np.full(exg.shape, 255, dtype="uint8")
                cov[valid] = green[valid].astype("uint8")

                w = Window(0, row, width, nrows)
                exg_dst.write(exg_i, 1, window=w)
                cov_dst.write(cov, 1, window=w)
                if write_rgb:
                    rgb_out = bands.copy()
                    rgb_out[:, ~valid] = 0
                    rgb_dst.write(rgb_out, window=w)

                v = exg[valid]
                n_valid += v.size
                n_green += int(green.sum())
                exg_sum += float(v.sum())
                hist += np.histogram(np.clip(v, -1, 2), bins=hist_edges)[0]
                valid_coarse_rows.append(valid)

        _write_display(src, out / "rgb_display.tif", display_res, a_idx)

    valid_full = np.vstack(valid_coarse_rows)
    footprint = _footprint(valid_full, transform, src_crs=str(src.crs))
    (out / "footprint.geojson").write_text(json.dumps(footprint))

    def pct(q):
        if n_valid == 0:
            return None
        c = np.cumsum(hist)
        i = int(np.searchsorted(c, q * c[-1]))
        return round(float(hist_edges[min(i + 1, len(hist_edges) - 1)]), 3)

    summary = {
        "flight": name,
        "source": Path(src_path).name,
        "crs": str(src.crs),
        "source_resolution_m": round(src_res, 4),
        "working_resolution_m": round(res, 4),
        "mapped_area_ha": round(n_valid * px_area_m2 / 10_000, 4),
        "green_cover_ha": round(n_green * px_area_m2 / 10_000, 4),
        "green_cover_pct": round(100 * n_green / n_valid, 1) if n_valid else None,
        "exg_mean": round(exg_sum / n_valid, 4) if n_valid else None,
        "exg_p10": pct(0.10), "exg_p50": pct(0.50), "exg_p90": pct(0.90),
        "green_threshold_exg": green_threshold,
        "note": "Green cover = any green vegetation (trees, shrubs, grass). RGB greenness, not NDVI.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _write_display(src, path: Path, display_res: float, a_idx: int | None):
    """Lighter RGB layer for the web map, written as a Cloud Optimized GeoTIFF."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.shutil import copy as rio_copy
    from rasterio.transform import Affine

    src_res = abs(src.transform.a)
    display_res = max(display_res, src_res)
    scale = display_res / src_res
    width = max(1, math.floor(src.width / scale))
    height = max(1, math.floor(src.height / scale))
    transform = src.transform @ Affine.scale(src.width / width, src.height / height)
    rgb = src.read([1, 2, 3], out_shape=(3, height, width), resampling=Resampling.average)
    alpha = src.read(a_idx, out_shape=(height, width), resampling=Resampling.nearest) if a_idx else None
    mask = _valid_mask(rgb, alpha).astype("uint8") * 255

    tmp = path.with_suffix(".tmp.tif")
    prof = {"driver": "GTiff", "width": width, "height": height, "count": 3, "dtype": "uint8",
            "crs": src.crs, "transform": transform, "tiled": True, "blockxsize": 512,
            "blockysize": 512, "photometric": "RGB"}
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(rgb)
            dst.write_mask(mask)
        rio_copy(tmp, path, driver="COG", COMPRESS="JPEG", QUALITY=85, OVERVIEWS="AUTO")
    tmp.unlink(missing_ok=True)
    Path(str(tmp) + ".msk").unlink(missing_ok=True)


def _footprint(valid: np.ndarray, transform, src_crs: str, cell_m: float = 1.0) -> dict:
    """Outline of mapped area as GeoJSON in EPSG:4326 (holes under 0.5 ha filled)."""
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import Polygon, shape
    from rasterio.transform import Affine
    from shapely.ops import unary_union

    step = max(1, round(cell_m / abs(transform.a)))
    h, w = valid.shape
    hh, ww = h // step, w // step
    if hh == 0 or ww == 0:
        coarse, t = valid.astype("uint8"), transform
    else:
        coarse = valid[: hh * step, : ww * step].reshape(hh, step, ww, step).mean(axis=(1, 3)) >= 0.5
        coarse = coarse.astype("uint8")
        t = transform @ Affine.scale(step, step)
    polys = [shape(g) for g, v in shapes(coarse, mask=coarse == 1, transform=t) if v == 1]
    if not polys:
        return {"type": "FeatureCollection", "features": []}
    geom = unary_union(polys)
    parts = list(getattr(geom, "geoms", [geom]))
    total = sum(p.area for p in parts)
    min_part = min(1000.0, 0.01 * total)  # specks: under 0.1 ha or 1% of the area
    min_hole = min(5000.0, 0.02 * total)  # small gaps inside are filled
    cleaned = []
    for p in parts:
        if p.area < min_part:
            continue
        holes = [r for r in p.interiors if Polygon(r).area >= min_hole]
        cleaned.append(Polygon(p.exterior, holes))
    if not cleaned:
        return {"type": "FeatureCollection", "features": []}
    geom = unary_union(cleaned).simplify(cell_m, preserve_topology=True)
    gs = gpd.GeoSeries([geom], crs=src_crs)
    area_ha = float(gs.area.iloc[0]) / 10_000
    return json.loads(gpd.GeoDataFrame({"area_ha": [round(area_ha, 4)]}, geometry=gs.to_crs(4326)).to_json())


def export_app_layers(flight_dir: str | Path, res: float = 0.5) -> dict:
    """Coarser copies of the analysis layers for the web app (small enough for git).

    greenness_exg_app.tif  mean ExG x 1000 per cell (int16)
    green_cover_app.tif    % of each cell that is green, 0-100 (uint8, 255 = no data)
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine

    d = Path(flight_dir)
    written = {}
    with rasterio.open(d / "greenness_exg.tif") as src:
        f = max(1, round(res / abs(src.transform.a)))
        w, h = max(1, src.width // f), max(1, src.height // f)
        t = src.transform @ Affine.scale(src.width / w, src.height / h)
        exg = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True)
        prof = src.profile | {"width": w, "height": h, "transform": t}
        with rasterio.open(d / "greenness_exg_app.tif", "w", **prof) as dst:
            dst.write(exg.filled(EXG_NODATA).astype("int16"), 1)
        written["greenness_exg_app.tif"] = (h, w)

    with rasterio.open(d / "green_cover.tif") as src:
        cov = src.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True)
        frac = np.full((h, w), 255, dtype="uint8")
        ok = ~np.ma.getmaskarray(cov)
        frac[ok] = np.clip(np.round(cov.data[ok].astype("float32") * 100), 0, 100).astype("uint8")
        prof = src.profile | {"width": w, "height": h, "transform": t}
        with rasterio.open(d / "green_cover_app.tif", "w", **prof) as dst:
            dst.write(frac, 1)
        written["green_cover_app.tif"] = (h, w)
    return written


def common_boundary(footprint_paths: list[str | Path], out_path: str | Path, crs: str = "EPSG:32631") -> float:
    """Area covered by every flight (intersection). Returns area in ha."""
    import geopandas as gpd

    geoms = [gpd.read_file(p).to_crs(crs).union_all() for p in footprint_paths]
    common = geoms[0]
    for g in geoms[1:]:
        common = common.intersection(g)
    gs = gpd.GeoSeries([common], crs=crs)
    area = float(gs.area.iloc[0]) / 10_000
    gpd.GeoDataFrame({"area_ha": [round(area, 4)], "flights": [len(geoms)]}, geometry=gs.to_crs(4326)).to_file(out_path, driver="GeoJSON")
    return area


def utm_crs(lon: float, lat: float) -> str:
    """WGS 84 / UTM zone EPSG code for a point."""
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def to_projected(src_path, dst_path, block_rows: int = 2048) -> str | None:
    """If an orthomosaic is in latitude/longitude, write a UTM copy (same pixel size in metres,
    tiled, with an alpha band for no-data). Returns the new CRS, or None when it was already projected."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import calculate_default_transform
    from rasterio.windows import Window

    with rasterio.open(src_path) as src:
        if src.crs is None:
            raise ValueError(f"{src_path}: no coordinate system")
        if src.crs.is_projected:
            return None
        l, b, r, t = src.bounds
        dst_crs = utm_crs((l + r) / 2, (b + t) / 2)
        # pixel size in metres from the source's degree size at the image centre
        lat = math.radians((b + t) / 2)
        px = min(abs(src.transform.a) * 111_320 * math.cos(lat), abs(src.transform.e) * 110_574)
        transform, width, height = calculate_default_transform(src.crs, dst_crs, src.width, src.height,
                                                               *src.bounds, resolution=px)
        a_idx = _alpha_index(src)
        vrt_opts = dict(crs=dst_crs, transform=transform, width=width, height=height,
                        resampling=Resampling.bilinear)
        if a_idx is None:
            vrt_opts["add_alpha"] = True
        with WarpedVRT(src, **vrt_opts) as vrt:
            alpha_band = vrt.count if a_idx is None else a_idx
            prof = {"driver": "GTiff", "width": width, "height": height, "count": 4, "dtype": "uint8",
                    "crs": dst_crs, "transform": transform, "tiled": True, "blockxsize": 512, "blockysize": 512,
                    "compress": "deflate", "BIGTIFF": "IF_SAFER"}
            with rasterio.open(dst_path, "w", **prof) as dst:
                for row in range(0, height, block_rows):
                    n = min(block_rows, height - row)
                    w = Window(0, row, width, n)
                    rgb = vrt.read([1, 2, 3], window=w)
                    a = vrt.read(alpha_band, window=w, resampling=Resampling.nearest)
                    dst.write(np.concatenate([rgb, a[None].astype("uint8")]), window=w)
                dst.colorinterp = [rasterio.enums.ColorInterp.red, rasterio.enums.ColorInterp.green,
                                   rasterio.enums.ColorInterp.blue, rasterio.enums.ColorInterp.alpha]
    return dst_crs
