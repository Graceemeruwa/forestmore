"""Site-level analysis on a common grid.

Works from the light app layers each flight produces (0.3-0.5 m), so it runs
in seconds and can be re-run in the web app for any uploaded boundary.

    grid      common 0.5 m grid over the site boundary (UTM)
    water     open water, agreed across flights
    change    green cover gained / lost between two flights
    plantable open ground in a dry-season flight, minus water and a water buffer
    zones     management blocks (owner file, or a regular grid)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DRY_MONTHS = {11, 12, 1, 2, 3}  # south-west Nigeria dry season, roughly Nov-Mar


def season(flight: str) -> str:
    """'dry' or 'wet' from a YYYY-MM flight name."""
    month = int(flight.split("-")[1])
    return "dry" if month in DRY_MONTHS else "wet"


# ---------------------------------------------------------------- grid

@dataclass
class Grid:
    transform: object
    shape: tuple[int, int]
    crs: str
    res: float

    @property
    def cell_ha(self) -> float:
        return self.res * self.res / 10_000

    @property
    def bounds(self):
        t = self.transform
        h, w = self.shape
        return (t.c, t.f + h * t.e, t.c + w * t.a, t.f)


def make_grid(boundary, res: float = 0.5, crs: str = "EPSG:32631") -> Grid:
    from rasterio.transform import from_origin

    b = boundary.to_crs(crs)
    minx, miny, maxx, maxy = b.total_bounds
    minx, miny = math.floor(minx / res) * res, math.floor(miny / res) * res
    maxx, maxy = math.ceil(maxx / res) * res, math.ceil(maxy / res) * res
    w, h = int(round((maxx - minx) / res)), int(round((maxy - miny) / res))
    return Grid(from_origin(minx, maxy, res, res), (h, w), crs, res)


def rasterize_boundary(boundary, grid: Grid) -> np.ndarray:
    from rasterio.features import rasterize

    geoms = list(boundary.to_crs(grid.crs).geometry)
    return rasterize(((g, 1) for g in geoms), out_shape=grid.shape, transform=grid.transform,
                     fill=0, dtype="uint8").astype(bool)


def read_on_grid(path, grid: Grid, bands=1, resampling="average", nodata=None) -> np.ndarray:
    """Read raster band(s) reprojected onto the grid as float with NaN for no data.

    Reads through a warped view at the grid's size, so large source rasters are
    never held in memory at full resolution.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    rs = getattr(Resampling, resampling)
    idx = [bands] if isinstance(bands, int) else list(bands)
    h, w = grid.shape
    with rasterio.open(path) as src:
        opts = {"crs": grid.crs, "transform": grid.transform, "width": w, "height": h, "resampling": rs}
        nd = src.nodata if nodata is None else nodata
        if nd is not None:
            opts["src_nodata"] = nd
            opts["nodata"] = nd
        with WarpedVRT(src, **opts) as vrt:
            data = vrt.read(idx, masked=True)
    out = data.astype("float32").filled(np.nan)
    return out[0] if isinstance(bands, int) else out


# ---------------------------------------------------------------- water

def water_from_rgb(rgb: np.ndarray, min_area_m2: float = 2000.0, res: float = 0.5) -> np.ndarray:
    """Open water from an RGB array (3, h, w) float with NaN outside the image.

    Water in these images is grey and smooth: low colour saturation, not green,
    mid brightness, little texture. Small patches are dropped.
    """
    from scipy import ndimage as ndi

    valid = np.isfinite(rgb).all(axis=0)
    x = np.nan_to_num(rgb)
    r, g, b = x
    total = r + g + b + 1e-6
    exg = (2 * g - r - b) / total
    chroma = x.max(axis=0) - x.min(axis=0)
    bright = x.mean(axis=0)
    k = max(3, int(round(2.5 / res)))
    m1 = ndi.uniform_filter(bright, k)
    m2 = ndi.uniform_filter(bright ** 2, k)
    texture = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
    cand = valid & (chroma < 28) & (exg < 0.06) & (bright > 50) & (bright < 175) & (texture < 12)
    it = max(1, int(round(1.0 / res)))
    cand = ndi.binary_opening(cand, iterations=it)
    cand = _drop_small(cand, min_area_m2 / (res * res))
    cand = ndi.binary_fill_holes(ndi.binary_closing(cand, iterations=it * 2))
    return cand & valid


def _drop_small(mask: np.ndarray, min_cells: float) -> np.ndarray:
    from scipy import ndimage as ndi

    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_cells
    return keep[lab]


def combine_water(masks: list[np.ndarray], covered: list[np.ndarray], min_area_m2=2000.0, res=0.5) -> np.ndarray:
    """Water seen in at least half of the flights covering each cell (at least 2 when possible)."""
    votes = np.sum([m & c for m, c in zip(masks, covered)], axis=0)
    n = np.sum(covered, axis=0)
    need = np.where(n >= 2, np.maximum(2, np.ceil(n / 2)), 1)
    water = (votes >= need) & (n > 0)
    return _drop_small(water, min_area_m2 / (res * res))


# ---------------------------------------------------------------- change

GREEN_CELL_PCT = 50  # a cell counts as green when at least half of it is green


def change_map(cover_a: np.ndarray, cover_b: np.ndarray, threshold=GREEN_CELL_PCT) -> np.ndarray:
    """0 not green both, 1 gained, 2 lost, 3 green both, 255 no data."""
    out = np.full(cover_a.shape, 255, dtype="uint8")
    ok = np.isfinite(cover_a) & np.isfinite(cover_b)
    a = cover_a >= threshold
    b = cover_b >= threshold
    out[ok & ~a & ~b] = 0
    out[ok & ~a & b] = 1
    out[ok & a & ~b] = 2
    out[ok & a & b] = 3
    return out


VEG_WINDOW_M = 5.0     # vegetation share is averaged over about 5 m (a few crowns), not single 0.5 m cells
VEG_SHARE_PCT = 50     # a place is vegetated when at least half of it is green
DENSER_STEP_PCT = 25   # vegetated in both years, but the green share rose (or fell) by 25 points or more

# classes of vegetation_change
NO_VEG, BECAME_VEG, LOST_VEG, STABLE_VEG, DENSER, THINNER, NODATA = 0, 1, 2, 3, 4, 5, 255


def smoothed_share(cover: np.ndarray, land: np.ndarray, res: float, window_m: float = VEG_WINDOW_M) -> np.ndarray:
    """Green share (%) averaged over a moving window of about `window_m`, using land cells only."""
    from scipy import ndimage as ndi

    k = max(1, int(round(window_m / res))) | 1
    ok = land & np.isfinite(cover)
    num = ndi.uniform_filter(np.where(ok, cover, 0.0).astype("float64"), k)
    den = ndi.uniform_filter(ok.astype("float64"), k)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    out[~ok] = np.nan
    return out.astype("float32")


def vegetation_change(cover_a, cover_b, land, res: float, window_m: float = VEG_WINDOW_M,
                      veg_pct: float = VEG_SHARE_PCT, step_pct: float = DENSER_STEP_PCT) -> np.ndarray:
    """Vegetation change between two drone flights from the green share of each cell, smoothed over ~5 m.

    Classes: BECAME_VEG (not vegetated -> vegetated), LOST_VEG (vegetated -> not), DENSER / THINNER (vegetated
    in both, share up / down by `step_pct` or more), STABLE_VEG, NO_VEG, NODATA."""
    sa = smoothed_share(cover_a, land, res, window_m)
    sb = smoothed_share(cover_b, land, res, window_m)
    ok = np.isfinite(sa) & np.isfinite(sb)
    va, vb = sa >= veg_pct, sb >= veg_pct
    out = np.full(sa.shape, NODATA, "uint8")
    out[ok & ~va & ~vb] = NO_VEG
    out[ok & ~va & vb] = BECAME_VEG
    out[ok & va & ~vb] = LOST_VEG
    both = ok & va & vb
    out[both] = STABLE_VEG
    out[both & (sb - sa >= step_pct)] = DENSER
    out[both & (sa - sb >= step_pct)] = THINNER
    return out


def vegetated(cover, land, res: float) -> np.ndarray:
    """Vegetated cells (green share of at least 50% over ~5 m)."""
    s = smoothed_share(cover, land, res)
    return np.isfinite(s) & (s >= VEG_SHARE_PCT)


def vegetation_mask(site: "Site", flight: str, land: np.ndarray) -> np.ndarray:
    """Vegetated land cells of one flight: the Random Forest map where there is one, else the green-share rule."""
    if flight in site.rf:
        return (site.rf[flight] == 1) & land
    return vegetated(site.cover[flight], land, site.grid.res) & land


def site_change(site: "Site", lo: str, hi: str, land: np.ndarray) -> np.ndarray:
    """Vegetation change between two flights. With Random Forest maps for both: post-classification comparison
    (new, lost, in both, in neither); otherwise the green-share rule with denser / thinner."""
    if lo in site.rf and hi in site.rf:
        a, b = site.rf[lo], site.rf[hi]
        ok = land & (a != 255) & (b != 255)
        va, vb = a == 1, b == 1
        out = np.full(a.shape, NODATA, "uint8")
        out[ok & ~va & ~vb] = NO_VEG
        out[ok & ~va & vb] = BECAME_VEG
        out[ok & va & ~vb] = LOST_VEG
        out[ok & va & vb] = STABLE_VEG
        return out
    return vegetation_change(site.cover[lo], site.cover[hi], land, site.grid.res)


# ---------------------------------------------------------------- plantable

def near_points(xy, grid: "Grid", radius_m: float) -> np.ndarray:
    """Cells within `radius_m` of any point (x, y in the grid CRS)."""
    from scipy import ndimage as ndi

    mask = np.zeros(grid.shape, bool)
    if xy is None or len(xy) == 0 or radius_m <= 0:
        return mask
    rows, cols = _xy_to_rc(np.asarray(xy, float), grid)
    ok = (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
    mask[rows[ok], cols[ok]] = True
    if not mask.any():
        return mask
    return ndi.distance_transform_edt(~mask) * grid.res <= radius_m


def disks(xy, radii_m, grid: "Grid", out: np.ndarray | None = None, code: int = 1) -> np.ndarray:
    """Paint a filled disk of the given radius around each point (uint8 codes; later calls overwrite)."""
    out = np.zeros(grid.shape, "uint8") if out is None else out
    if xy is None or len(xy) == 0:
        return out
    xy = np.asarray(xy, float).reshape(-1, 2)
    radii = np.broadcast_to(np.asarray(radii_m, float), (len(xy),))
    rows, cols = _xy_to_rc(xy, grid)
    h, w = grid.shape
    for r, c, rad in zip(rows, cols, radii):
        k = max(0, int(np.ceil(rad / grid.res)))
        r0, r1, c0, c1 = max(0, r - k), min(h, r + k + 1), max(0, c - k), min(w, c + k + 1)
        if r0 >= r1 or c0 >= c1:
            continue
        yy, xx = np.ogrid[r0:r1, c0:c1]
        disk = (yy - r) ** 2 + (xx - c) ** 2 <= max(k, 0.5) ** 2
        out[r0:r1, c0:c1][disk] = code
    return out


def combine_plants(trees_xy, trees_radius, young_xy, min_sep_m: float = 1.0):
    """Young plants that are not already part of a detected larger tree crown.

    A young plant is dropped when its centre lies within the larger tree's crown
    radius (at least `min_sep_m`). Returns a boolean keep-mask for young_xy.
    """
    young_xy = np.asarray(young_xy, float).reshape(-1, 2)
    if len(young_xy) == 0 or trees_xy is None or len(trees_xy) == 0:
        return np.ones(len(young_xy), bool)
    from scipy.spatial import cKDTree

    trees_xy = np.asarray(trees_xy, float).reshape(-1, 2)
    radius = np.maximum(np.asarray(trees_radius, float), min_sep_m)
    tree = cKDTree(young_xy)
    drop = np.zeros(len(young_xy), bool)
    for (x, y), r in zip(trees_xy, radius):
        for i in tree.query_ball_point((x, y), r):
            drop[i] = True
    return ~drop


def plantable_area(cover_dry: np.ndarray, water: np.ndarray, inside: np.ndarray, res: float,
                   open_max_pct: float = 30, water_buffer_m: float = 15, min_patch_m2: float = 100,
                   exclude: np.ndarray | None = None, drop_paths: bool = True) -> np.ndarray:
    """Open ground that could be planted.

    Uses a dry-season flight, when grass is brown and mostly trees and shrubs stay
    green. Open = less than `open_max_pct` % green. Excludes water plus a buffer
    and drops patches smaller than `min_patch_m2`. `exclude` removes further cells,
    e.g. ground around trees and seedlings already planted (see near_points).
    Paths and tracks (long, narrow open strips; see pathways) are left out. Buildings are not separated yet.
    """
    from scipy import ndimage as ndi

    open_ground = np.isfinite(cover_dry) & (np.nan_to_num(cover_dry, nan=100) < open_max_pct)
    near_water = water.copy()
    if water_buffer_m > 0 and water.any():
        dist = ndi.distance_transform_edt(~water) * res
        near_water = dist <= water_buffer_m
    plant = open_ground & inside & ~near_water
    if exclude is not None:
        plant &= ~exclude
    plant = _drop_small(plant, min_patch_m2 / (res * res))
    return plant & ~pathways(plant, res) if drop_paths else plant


PATH_MAX_WIDTH_M = 6.0    # paths and tracks: open strips narrower than this ...
PATH_MIN_RATIO = 5.0      # ... and at least this many times longer than wide ...
PATH_MIN_LENGTH_M = 20.0  # ... and at least this long


def pathways(open_patches: np.ndarray, res: float, max_width_m: float = PATH_MAX_WIDTH_M,
             min_ratio: float = PATH_MIN_RATIO, min_length_m: float = PATH_MIN_LENGTH_M) -> np.ndarray:
    """Open patches shaped like a path or track (long and narrow), which are not planted.

    Length and width are those of the ellipse with the same second moments as the patch."""
    from scipy import ndimage as ndi

    out = np.zeros(open_patches.shape, bool)
    lab, n = ndi.label(open_patches, structure=np.ones((3, 3), bool))
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        rr, cc = np.nonzero(lab[sl] == i)
        if len(rr) < 3:
            continue
        ev = np.linalg.eigvalsh(np.cov(np.vstack([rr, cc])) + np.eye(2) / 12)   # + pixel's own spread
        length, width = 4 * np.sqrt(ev[1]) * res, max(4 * np.sqrt(max(ev[0], 0)) * res, res)
        if width < max_width_m and length >= min_length_m and length / width >= min_ratio:
            sub = out[sl]
            sub[lab[sl] == i] = True
    return out


# ---------------------------------------------------------------- zones

def grid_zones(boundary, size_m: float = 100, crs: str = "EPSG:32631", min_ha: float = 0.05):
    """Regular blocks over the site, clipped to the boundary, named A1, A2 ... B1 (rows from north)."""
    import geopandas as gpd
    from shapely.geometry import box

    b = boundary.to_crs(crs)
    site = b.union_all()
    minx, miny, maxx, maxy = site.bounds
    ncols = math.ceil((maxx - minx) / size_m)
    nrows = math.ceil((maxy - miny) / size_m)
    names, geoms = [], []
    for r in range(nrows):
        for c in range(ncols):
            cell = box(minx + c * size_m, maxy - (r + 1) * size_m, minx + (c + 1) * size_m, maxy - r * size_m)
            g = cell.intersection(site)
            if g.is_empty or g.area / 10_000 < min_ha:
                continue
            names.append(f"{_row_label(r)}{c + 1}")
            geoms.append(g)
    return gpd.GeoDataFrame({"zone": names}, geometry=geoms, crs=crs)


def _row_label(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, rem = divmod(i - 1, 26)
        s = chr(65 + rem) + s
    return s


def zones_from_file(gdf, name_field: str | None = None, crs: str = "EPSG:32631"):
    z = gdf.to_crs(crs).copy()
    z = z[z.geometry.notna() & z.geom_type.isin(["Polygon", "MultiPolygon"])]
    if name_field and name_field in z.columns:
        z["zone"] = z[name_field].astype(str)
    else:
        z["zone"] = [f"Z{i + 1}" for i in range(len(z))]
    return z[["zone", "geometry"]].reset_index(drop=True)


def zone_raster(zones, grid: Grid) -> np.ndarray:
    """Zone index per cell (0 = none, k = row k-1 of zones)."""
    from rasterio.features import rasterize

    shapes = ((g, i + 1) for i, g in enumerate(zones.to_crs(grid.crs).geometry))
    return rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0, dtype="int32")


def zone_table(zones, zid: np.ndarray, grid: Grid, cover: np.ndarray, water: np.ndarray,
               plantable: np.ndarray, per_ha: float, allowance: float, trees_xy=None):
    """Per-zone summary. cover = % green per cell for the chosen flight."""
    import pandas as pd

    n = len(zones)
    ca = grid.cell_ha

    def total(mask):
        return np.bincount(zid[mask].ravel(), minlength=n + 1)[1:] * ca

    valid = np.isfinite(cover)
    land = valid & ~water
    area = total(zid > 0)
    mapped = total((zid > 0) & valid)
    water_ha = total((zid > 0) & water)
    land_ha = total((zid > 0) & land)
    green_sum = np.bincount(zid[land].ravel(), weights=cover[land].ravel(), minlength=n + 1)[1:]
    land_cells = np.bincount(zid[land].ravel(), minlength=n + 1)[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        green_pct = np.where(land_cells > 0, green_sum / land_cells, np.nan)
    plant_ha = total((zid > 0) & plantable)
    seedlings = np.ceil(plant_ha * per_ha * (1 + allowance)).astype(int)
    df = pd.DataFrame({
        "zone": zones["zone"].values, "area_ha": area, "mapped_ha": mapped, "water_ha": water_ha,
        "land_ha": land_ha, "green_cover_pct": green_pct, "plantable_ha": plant_ha, "seedlings": seedlings,
    })
    if trees_xy is not None and len(trees_xy):
        rows, cols = _xy_to_rc(trees_xy, grid)
        ok = (rows >= 0) & (rows < grid.shape[0]) & (cols >= 0) & (cols < grid.shape[1])
        z = zid[rows[ok], cols[ok]]
        counts = np.bincount(z, minlength=n + 1)[1:]
        df["trees"] = counts
        with np.errstate(invalid="ignore", divide="ignore"):
            df["trees_per_ha"] = np.where(land_ha > 0, counts / land_ha, np.nan)
    df = df[df["mapped_ha"] > 0].reset_index(drop=True)
    return df.round({"area_ha": 2, "mapped_ha": 2, "water_ha": 2, "land_ha": 2, "green_cover_pct": 1,
                     "plantable_ha": 2, "trees_per_ha": 1})


def _xy_to_rc(xy, grid: Grid):
    xy = np.asarray(xy, dtype=float)
    t = grid.transform
    cols = np.floor((xy[:, 0] - t.c) / t.a).astype(int)
    rows = np.floor((xy[:, 1] - t.f) / t.e).astype(int)
    return rows, cols


# ---------------------------------------------------------------- loading a site

@dataclass
class Site:
    grid: Grid
    inside: np.ndarray
    flights: list[str]
    cover: dict          # flight -> % green per cell (NaN outside image)
    exg: dict            # flight -> mean ExG per cell
    water_by_flight: dict
    water: np.ndarray
    summaries: dict
    rf: dict = field(default_factory=dict)   # flight -> Random Forest class (0 no veg, 1 veg, 2 water, 255 no data)


def load_site(results_dir, boundary=None, res: float = 0.5) -> Site:
    """Load every processed flight onto a common grid over the boundary.

    boundary: GeoDataFrame; default = site_boundary.geojson in results_dir.
    """
    import geopandas as gpd

    d = Path(results_dir)
    if boundary is None:
        boundary = gpd.read_file(d / "site_boundary.geojson")
    flights = sorted(p.parent.name for p in d.glob("*/summary.json"))
    if not flights:
        raise FileNotFoundError(f"no processed flights in {d}")
    grid = make_grid(boundary, res)
    inside = rasterize_boundary(boundary, grid)
    cover, exg, wb, covered, summ, rf = {}, {}, {}, [], {}, {}
    for f in flights:
        fd = d / f
        c = read_on_grid(fd / "green_cover_app.tif", grid, nodata=255)
        c[~inside] = np.nan
        cover[f] = c
        e = read_on_grid(fd / "greenness_exg_app.tif", grid) / 1000.0
        e[~inside] = np.nan
        exg[f] = e
        rgb = read_on_grid(fd / "rgb_display.tif", grid, bands=[1, 2, 3])
        rgb[:, ~inside] = np.nan
        wb[f] = water_from_rgb(rgb, res=res)
        covered.append(np.isfinite(c))
        summ[f] = json.loads((fd / "summary.json").read_text())
        if (fd / "veg_class_rf.tif").exists():
            k = read_on_grid(fd / "veg_class_rf.tif", grid, resampling="nearest", nodata=255)
            rf[f] = np.where(np.isfinite(k) & inside, k, 255).astype("uint8")
    water = combine_water([wb[f] for f in flights], covered, res=res) & inside
    return Site(grid, inside, flights, cover, exg, wb, water, summ, rf)


def site_summary(site: Site, flight: str) -> dict:
    c = site.cover[flight]
    valid = np.isfinite(c)
    land = valid & ~site.water
    ca = site.grid.cell_ha
    return {
        "flight": flight,
        "season": season(flight),
        "boundary_ha": round(float(site.inside.sum() * ca), 2),
        "mapped_ha": round(float(valid.sum() * ca), 2),
        "water_ha": round(float((site.water & valid).sum() * ca), 2),
        "land_ha": round(float(land.sum() * ca), 2),
        "green_cover_pct_of_land": round(float(np.nanmean(c[land])), 1) if land.any() else None,
        "green_cover_ha": round(float(np.nansum(c[land]) / 100 * ca), 2),
        "exg_median": round(float(np.nanmedian(site.exg[flight][land])), 3) if land.any() else None,
    }


def select_flights(flights: list[str], wanted) -> list[str]:
    """Flights to show: those in `wanted` (a list of YYYY-MM) that exist, else all.

    Lets a site compare like with like (e.g. only the dry-season flights Nov 2022 and Dec 2026)
    without deleting other results.
    """
    if not wanted:
        return list(flights)
    keep = [f for f in flights if f in {str(w) for w in wanted}]
    return keep or list(flights)


def pick_dry_flight(flights: list[str]) -> tuple[str, bool]:
    """Latest dry-season flight, else latest flight. Returns (flight, is_dry)."""
    dry = [f for f in flights if season(f) == "dry"]
    return (dry[-1], True) if dry else (flights[-1], False)
