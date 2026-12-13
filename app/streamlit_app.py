"""PlantMore - plantation monitoring made easy (Streamlit web app).

Run locally:  streamlit run app/streamlit_app.py
Reads the results the workflow writes to results/<site>/.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GDAL_CACHEMAX", "64")  # MB; keeps raster reads from holding memory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import folium  # noqa: E402
import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

def _fresh_plantmore():
    """Reload the plantmore package when its files changed since it was imported.

    Streamlit only reloads the app script on a redeploy; modules in src/ would otherwise stay
    in memory in their old version, so new app code could call functions they do not have yet.
    """
    src = ROOT / "src" / "plantmore"
    stamp = tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in src.glob("*.py")))
    previous = getattr(sys, "_plantmore_stamp", None)
    if previous is not None and previous != stamp:
        for m in [m for m in sys.modules if m == "plantmore" or m.startswith("plantmore.")]:
            del sys.modules[m]
        st.cache_data.clear()
        st.cache_resource.clear()
    sys._plantmore_stamp = stamp
    # New results (a new flight, satellite update) or changed site settings: drop cached data too.
    data = _data_stamp()
    if getattr(sys, "_plantmore_data_stamp", None) not in (None, data):
        st.cache_data.clear()
        st.cache_resource.clear()
    sys._plantmore_data_stamp = data


def _data_stamp() -> tuple:
    """Names, sizes and times of the result and site-setting files the app reads."""
    files = [*(ROOT / "results").glob("*/*/*"), *(ROOT / "results").glob("*/*.*"), *(ROOT / "sites").glob("*/*")]
    return tuple(sorted((str(p.relative_to(ROOT)), p.stat().st_mtime_ns, p.stat().st_size)
                        for p in files if p.is_file()))


_fresh_plantmore()

from plantmore import planner, render  # noqa: E402
from plantmore import site as S  # noqa: E402
from plantmore.aoi import load_boundary  # noqa: E402

RESULTS = ROOT / "results"
DEFAULT_SITE = "awba"
SITE_NAMES = {"awba": "Awba Dam Rehabilitation Site, University of Ibadan"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NICE = {"zone": "Zone", "area_ha": "Area (ha)", "mapped_ha": "Mapped (ha)", "water_ha": "Water (ha)",
        "land_ha": "Land (ha)", "green_cover_pct": "Green cover (%)", "plantable_ha": "Plantable (ha)",
        "seedlings": "Seedlings", "trees": "Trees", "trees_per_ha": "Trees per ha", "flight": "Flight",
        "season": "Season", "green_cover_ha": "Green cover (ha)", "green_cover_pct_of_land": "Green cover (% of land)",
        "exg_median": "Greenness score"}
PAGES = ["Overview", "Map", "Change analysis", "Trees and young plants", "Management zones",
         "Planting planner", "Vegetation trend", "Downloads", "Add a site", "About and methods"]

st.set_page_config(page_title="PlantMore - plantation monitoring", page_icon="🌱", layout="wide",
                   initial_sidebar_state="auto")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>", unsafe_allow_html=True)

MIN_SCORE = 0.3          # tree detector confidence used everywhere (0-1)
PLANT_GAP_FRACTION = 0.5  # keep new planting half a spacing away from existing plants
WATER_BUFFER_M = 15
OPEN_MAX_PCT = 30
REPLACEMENTS = 0.15
BLOCK_M = 100
SPACINGS = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0]


# ------------------------------------------------------------------ helpers

def release_memory():
    """Hand freed memory back to the system after heavy raster steps (Linux hosts)."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def label(flight: str) -> str:
    y, m = flight.split("-")
    return f"{MONTHS[int(m) - 1]} {y} ({S.season(flight)} season)"


def site_title(key: str) -> str:
    import json as _json

    t = site_setting(key, "title")   # sites/<key>/site.yaml is the source of truth
    if t:
        return str(t)
    p = RESULTS / key / "site.json"
    if p.exists():
        try:
            return _json.loads(p.read_text()).get("title") or key
        except ValueError:
            pass
    return SITE_NAMES.get(key, key)


def site_setting(key: str, name: str):
    """A setting from sites/<key>/site.yaml (e.g. which flights to show), or None."""
    import yaml as _yaml

    p = ROOT / "sites" / key / "site.yaml"
    try:
        return (_yaml.safe_load(p.read_text()) or {}).get(name) if p.exists() else None
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading drone results...")
def get_site(site_key: str, boundary_bytes: bytes | None, boundary_name: str | None):
    rdir = RESULTS / site_key
    boundary = None
    if boundary_bytes:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / boundary_name
            p.write_bytes(boundary_bytes)
            boundary = load_boundary(p)
    site = S.load_site(rdir, boundary=boundary)
    release_memory()
    return site


@st.cache_data(show_spinner=False)
def get_rgb_overlay(site_key: str, flight: str, _site, cache_key: str):
    rgb = S.read_on_grid(RESULTS / site_key / flight / "rgb_display.tif", _site.grid, bands=[1, 2, 3])
    rgb[:, ~_site.inside] = np.nan
    out = render.rgb_overlay(rgb, _site.grid)
    del rgb
    release_memory()
    return out


@st.cache_data(show_spinner=False, max_entries=24)
def overlay(kind: str, key: tuple, _site, _array=None):
    """Map overlay built once per (kind, key) and reused across reruns."""
    if kind == "cover":
        out = render.cover_overlay(_site.cover[key[0]], _site.grid)
    elif kind == "water":
        out = render.mask_overlay(_site.water, _site.grid, render.WATER)
    elif kind == "plantable":
        out = render.mask_overlay(_array, _site.grid, render.PLANTABLE)
    elif kind == "plants":
        out = render.classes_overlay(_array, _site.grid, {1: (255, 230, 0, 230), 2: (255, 79, 216, 230)})
    elif kind == "change":
        out = render.classes_overlay(_array, _site.grid, {1: render.GAIN, 2: render.LOSS})
    else:
        raise ValueError(kind)
    release_memory()
    return out


@st.cache_data(show_spinner=False)
def get_trees(site_key: str, flight: str) -> pd.DataFrame | None:
    p = RESULTS / site_key / flight / "trees.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def get_young(site_key: str, flight: str) -> pd.DataFrame | None:
    p = RESULTS / site_key / flight / "seedlings.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def get_s2(site_key: str) -> pd.DataFrame | None:
    p = RESULTS / site_key / "s2_ndvi.csv"
    if not p.exists():
        return None
    from plantmore.s2 import clean

    df = clean(pd.read_csv(p))
    return df if len(df) else None


def trees_inside(df: pd.DataFrame | None, site, min_score: float) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["x", "y", "lon", "lat", "score", "crown_w_m", "crown_h_m", "crown_area_m2"])
    d = df[df["score"] >= min_score]
    rows, cols = S._xy_to_rc(d[["x", "y"]].to_numpy(), site.grid)
    h, w = site.grid.shape
    ok = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    keep = np.zeros(len(d), bool)
    keep[ok] = site.inside[rows[ok], cols[ok]] & ~site.water[rows[ok], cols[ok]]
    return d[keep]


def base_map(site, height=520):
    b = gpd.GeoSeries.from_xy([site.grid.bounds[0], site.grid.bounds[2]],
                              [site.grid.bounds[1], site.grid.bounds[3]], crs=site.grid.crs).to_crs(4326)
    lat, lon = float(b.y.mean()), float(b.x.mean())
    m = folium.Map(location=[lat, lon], zoom_start=17, max_zoom=21, tiles=None, control_scale=True,
                   zoomSnap=0.25, zoomDelta=0.5)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite basemap", max_zoom=21, max_native_zoom=19).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street map", max_zoom=21, max_native_zoom=19, show=False).add_to(m)
    m.fit_bounds([[float(b.y.min()), float(b.x.min())], [float(b.y.max()), float(b.x.max())]])
    return m


def add_overlay(m, url_bounds, name, show=True, opacity=1.0):
    url, bounds = url_bounds
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name=name, opacity=opacity, show=show,
                                      interactive=False, zindex=2).add_to(m)


def add_boundary(m, site_boundary, zones=None):
    folium.GeoJson(site_boundary.to_crs(4326), name="Site boundary",
                   style_function=lambda f: {"color": "#ffffff", "weight": 2, "fill": False}).add_to(m)
    if zones is not None:
        folium.GeoJson(zones.to_crs(4326), name="Zones", show=True,
                       style_function=lambda f: {"color": "#ff3b30", "weight": 1, "fill": False},
                       tooltip=folium.GeoJsonTooltip(fields=["zone"])).add_to(m)


def add_trees(m, trees: pd.DataFrame, show=True, limit=6000):
    fg = folium.FeatureGroup(name=f"Larger trees ({len(trees):,})", show=show)
    t = trees.nlargest(limit, "score") if len(trees) > limit else trees
    for r in t.itertuples():
        folium.Circle([r.lat, r.lon], radius=max(0.3, (r.crown_w_m + r.crown_h_m) / 4), weight=1.5,
                      color="#ffe600", fill=True, fill_opacity=0.25,
                      tooltip=f"larger tree, confidence {r.score:.2f}, crown {r.crown_w_m:.1f} x {r.crown_h_m:.1f} m").add_to(fg)
    fg.add_to(m)


def add_young(m, young: pd.DataFrame, show=True, limit=15000):
    fg = folium.FeatureGroup(name=f"Young trees and seedlings ({len(young):,})", show=show)
    t = young.nlargest(limit, "crown_area_m2") if len(young) > limit else young
    for r in t.itertuples():
        folium.Circle([r.lat, r.lon], radius=max(0.25, r.crown_diameter_m / 2), weight=1.5, color="#ff4fd8",
                      fill=True, fill_opacity=0.3,
                      tooltip=f"young plant, crown about {r.crown_diameter_m:.1f} m across").add_to(fg)
    fg.add_to(m)


def show_map(m, key, height=520):
    folium.LayerControl(collapsed=True, position="topright").add_to(m)
    st_folium(m, height=height, use_container_width=True, returned_objects=[], key=key)


def zones_for(site, size_m, zone_file):
    if zone_file is not None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / zone_file.name
            p.write_bytes(zone_file.getvalue())
            if p.suffix.lower() == ".zip":
                import zipfile

                with zipfile.ZipFile(p) as z:
                    shp = [n for n in z.namelist() if n.lower().endswith(".shp")][0]
                g = gpd.read_file(f"zip://{p}!{shp}")
            else:
                g = gpd.read_file(p)
        name_field = next((c for c in g.columns if c.lower() in ("zone", "name", "block", "id")), None)
        return S.zones_from_file(g, name_field)
    return S.grid_zones(site_boundary_gdf(site), size_m=size_m)


def site_boundary_gdf(site):
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union

    geoms = [shape(g) for g, v in shapes(site.inside.astype("uint8"), mask=site.inside, transform=site.grid.transform) if v == 1]
    return gpd.GeoDataFrame(geometry=[unary_union(geoms).simplify(site.grid.res)], crs=site.grid.crs)


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.markdown('<div class="pm-logo">🌱 PlantMore</div><div class="pm-logo-sub">Drone-based plantation monitoring'
                '</div>', unsafe_allow_html=True)
    sites = sorted(p.name for p in RESULTS.iterdir() if (p / "site_boundary.geojson").exists()) if RESULTS.exists() else []
    if not sites:
        st.error("No processed sites found in results/.")
        st.stop()
    site_key = st.selectbox("Plantation", sites, index=sites.index(DEFAULT_SITE) if DEFAULT_SITE in sites else 0,
                            format_func=site_title)
    page = st.radio("Menu", PAGES, label_visibility="collapsed")
    with st.expander("Use my own boundary"):
        up = st.file_uploader("Shapefile (.zip), KML/KMZ, GeoJSON or GeoPackage",
                              type=["zip", "kml", "kmz", "geojson", "json", "gpkg"])
        st.caption("All figures are recalculated inside it. Leave empty for the site's own boundary. "
                   "To add a new plantation with its drone images, use 'Add a site'.")

boundary_bytes, boundary_name = (up.getvalue(), up.name) if up is not None else (None, None)
try:
    site = get_site(site_key, boundary_bytes, boundary_name)
except Exception as e:  # bad upload or no overlap
    st.error(f"Could not use that boundary: {e}")
    st.stop()

if not site.inside.any() or all(not np.isfinite(site.cover[f]).any() for f in site.flights):
    st.error("The uploaded boundary does not overlap any drone flight.")
    st.stop()

flights = S.select_flights(site.flights, site_setting(site_key, "flights"))
with st.sidebar:
    st.markdown("**Select years**")
    flight_a = st.selectbox("Flight", flights, index=len(flights) - 1, format_func=label, key="fa")
    flight_b = st.selectbox("Compare with", flights, index=0, format_func=label, key="fb")
    if up is not None:
        st.success("Using your boundary")
# counts, plantable ground and seedlings follow the selected flight (the latest dry-season flight up to it)
dry_flight, has_dry = S.pick_dry_flight([f for f in flights if f <= flight_a] or flights)
min_score = MIN_SCORE

boundary_gdf = site_boundary_gdf(site)
summ_a = S.site_summary(site, flight_a)

_span = f"{label(flights[0]).split(' (')[0]} to {label(flights[-1]).split(' (')[0]}" if len(flights) > 1 else label(flights[0])
st.markdown(f'<div class="pm-hero"><div><div class="pm-kicker">PlantMore · drone and satellite monitoring</div>'
            f'<div class="pm-title">{site_title(site_key)}</div>'
            f'<div class="pm-sub">Showing {label(flight_a)}, compared with {label(flight_b)}</div></div>'
            f'<div class="pm-chips"><span class="pm-chip">{summ_a["boundary_ha"]} ha</span>'
            f'<span class="pm-chip">{len(flights)} drone flights</span>'
            f'<span class="pm-chip">{_span}</span></div></div>', unsafe_allow_html=True)


def tree_count_for(flight):
    t = get_trees(site_key, flight)
    if t is None:
        return None
    return trees_inside(t, site, min_score)


def young_for(flight, big: pd.DataFrame | None):
    """Young plants inside the site, minus those that are part of a detected larger crown."""
    y = get_young(site_key, flight)
    if y is None:
        return None
    y = trees_inside(y.assign(score=1.0), site, 0.0).drop(columns="score")
    if big is not None and len(big) and len(y):
        keep = S.combine_plants(big[["x", "y"]].to_numpy(), (big["crown_w_m"] + big["crown_h_m"]).to_numpy() / 4,
                                y[["x", "y"]].to_numpy())
        y = y[keep]
    return y


def plants_for(flight):
    """(larger trees, young plants) for a flight; either can be None when not processed yet."""
    big = tree_count_for(flight)
    return big, young_for(flight, big)


def all_plant_xy(flight):
    big, young = plants_for(flight)
    parts = [d[["x", "y"]].to_numpy() for d in (big, young) if d is not None and len(d)]
    return np.vstack(parts) if parts else np.zeros((0, 2))


@st.cache_data(show_spinner=False, max_entries=12)
def _plantable(key: tuple, _site, dry: str, open_max, buffer_m, min_patch, plant_gap_m, _xy):
    exclude = S.near_points(_xy, _site.grid, plant_gap_m)
    out = S.plantable_area(_site.cover[dry], _site.water, _site.inside, _site.grid.res,
                           open_max_pct=open_max, water_buffer_m=buffer_m, min_patch_m2=min_patch,
                           exclude=exclude)
    release_memory()
    return out


def plantable_now(open_max=30, buffer_m=15, min_patch=100, plant_gap_m=1.5):
    return _plantable((site_key, boundary_name, dry_flight, open_max, buffer_m, min_patch, plant_gap_m, min_score),
                      site, dry_flight, open_max, buffer_m, min_patch, plant_gap_m, all_plant_xy(dry_flight))


def plantable_overlay(open_max=30, buffer_m=15, plant_gap_m=1.5):
    return overlay("plantable", (site_key, boundary_name, dry_flight, open_max, buffer_m, plant_gap_m, min_score),
                   site, plantable_now(open_max, buffer_m, plant_gap_m=plant_gap_m))


def plants_overlay(flight):
    """Larger trees (yellow) and young plants (pink) painted at crown size as one image layer."""
    big, young = plants_for(flight)
    n = (0 if big is None else len(big)) + (0 if young is None else len(young))
    if n == 0:
        return None, 0
    arr = np.zeros(site.grid.shape, "uint8")
    if big is not None and len(big):
        S.disks(big[["x", "y"]].to_numpy(), (big["crown_w_m"] + big["crown_h_m"]).to_numpy() / 4, site.grid, arr, 1)
    if young is not None and len(young):
        S.disks(young[["x", "y"]].to_numpy(), np.maximum(young["crown_diameter_m"].to_numpy() / 2, 0.5),
                site.grid, arr, 2)
    return overlay("plants", (flight, site_key, boundary_name, min_score), site, arr), n


def add_plants(m, flight, show=False):
    ov, n = plants_overlay(flight)
    if ov is not None:
        add_overlay(m, ov, f"Trees (yellow) and young plants (pink): {n:,}", show=show)


def latest_wet():
    wet = [f for f in flights if S.season(f) == "wet"]
    return wet[-1] if wet else None


# ------------------------------------------------------------------ extra layers (satellite NDVI, Meta canopy height)

def _read_native(path):
    """A single-band raster at its own resolution, NaN outside the site boundary, plus its grid."""
    import rasterio
    from rasterio.features import geometry_mask

    with rasterio.open(path) as s:
        a = s.read(1).astype("float32")
        if s.nodata is not None and not np.isnan(s.nodata):
            a[a == s.nodata] = np.nan
        g = S.Grid(s.transform, s.shape, str(s.crs), float(s.res[0]))
    out = geometry_mask(list(boundary_gdf.to_crs(g.crs).geometry), out_shape=g.shape, transform=g.transform)
    a[out] = np.nan
    return a, g


@st.cache_data(show_spinner=False, max_entries=16)
def get_ndvi(site_key: str, flight: str, cache_key: str):
    """(NDVI array, grid, info) for the Sentinel-2 composite around a flight, or None."""
    import json as _json

    p = RESULTS / site_key / flight / "s2_ndvi.tif"
    if not p.exists():
        return None
    a, g = _read_native(p)
    a[water_share(g) > 0.5] = np.nan   # open water mapped from the drone flights
    info = _json.loads((p.with_suffix(".json")).read_text()) if p.with_suffix(".json").exists() else {}
    return a, g, info


def water_share(g) -> np.ndarray:
    """Share (0-1) of each cell of a coarser grid g that is open water in the drone water map."""
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    out = np.zeros(g.shape, "float32")
    reproject(site.water.astype("float32"), out, src_transform=site.grid.transform, src_crs=site.grid.crs,
              dst_transform=g.transform, dst_crs=g.crs, resampling=Resampling.average)
    return out


@st.cache_data(show_spinner=False, max_entries=16)
def ndvi_overlay(key: tuple, _arr, _grid, change: bool = False):
    if change:
        return render.ramp_overlay(_arr, _grid, render.CHANGE_RAMP, -0.3, 0.3)
    return render.ramp_overlay(_arr, _grid, render.NDVI_RAMP, 0.0, 0.9)


@st.cache_data(show_spinner=False)
def get_chm(site_key: str, cache_key: str):
    """(canopy height array, grid, info, tree tops) from the Meta/WRI 1 m map, or None."""
    import json as _json

    p = RESULTS / site_key / "meta_chm.tif"
    if not p.exists():
        return None
    a, g = _read_native(p)
    info = _json.loads((RESULTS / site_key / "meta_chm.json").read_text())
    tops = pd.read_csv(RESULTS / site_key / "meta_treetops.csv")
    r, c = S._xy_to_rc(tops[["x", "y"]].to_numpy(), g)
    ok = (r >= 0) & (r < g.shape[0]) & (c >= 0) & (c < g.shape[1])
    keep = np.zeros(len(tops), bool)
    keep[ok] = np.isfinite(a[r[ok], c[ok]])
    return a, g, info, tops[keep].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def chm_overlay(key: tuple, _arr, _grid):
    return render.ramp_overlay(_arr, _grid, render.HEIGHT_RAMP, 2, 25, hide_below=2)


def height_at(xy: np.ndarray, chm, g, radius_m: float = 2.0) -> np.ndarray:
    """Tallest canopy-height value within radius_m of each point (NaN outside the map)."""
    from scipy import ndimage as ndi

    k = max(1, int(round(radius_m / g.res)))
    mx = ndi.maximum_filter(np.nan_to_num(chm, nan=-1), size=2 * k + 1)
    r, c = S._xy_to_rc(xy, g)
    ok = (r >= 0) & (r < g.shape[0]) & (c >= 0) & (c < g.shape[1])
    out = np.full(len(xy), np.nan)
    out[ok] = mx[r[ok], c[ok]]
    out[out < 0] = np.nan
    return out


def legend_bar(ramp, left: str, right: str, title: str):
    st.markdown(f'<div class="pm-legend"><div class="pm-legend-title">{title}</div>'
                f'<div class="pm-legend-bar" style="background:{render.ramp_css(ramp)}"></div>'
                f'<div class="pm-legend-ends"><span>{left}</span><span>{right}</span></div></div>',
                unsafe_allow_html=True)


def chm_date(info) -> str:
    d = (info.get("imagery_dates") or ["unknown date"])
    return ", ".join(pd.Timestamp(x).strftime("%-d %b %Y") if x[:2] in ("19", "20") else x for x in d)


# ------------------------------------------------------------------ pages

CLOSED_CANOPY_PCT = 80   # above this share of green land, crowns touch and plants cannot be counted one by one


def closed_canopy(f) -> bool:
    return (S.site_summary(site, f)["green_cover_pct_of_land"] or 0) >= CLOSED_CANOPY_PCT


def plant_xy_earlier(f):
    """The latest earlier flight with plant counts in an open canopy, and its plant positions."""
    for e in sorted([x for x in flights if x < f and S.season(x) == S.season(f)], reverse=True):
        xy = all_plant_xy(e)
        if len(xy) and not closed_canopy(e):
            return e, xy
    return None, np.zeros((0, 2))


def under_canopy(xy, f) -> int:
    """How many of the points stand in a 0.5 m cell that is at least half green in flight f."""
    if not len(xy):
        return 0
    r, c = S._xy_to_rc(xy, site.grid)
    ok = (r >= 0) & (r < site.grid.shape[0]) & (c >= 0) & (c < site.grid.shape[1])
    v = site.cover[f][r[ok], c[ok]]
    return int(np.sum(v >= S.GREEN_CELL_PCT))


def plant_card(col, f):
    big, young = plants_for(f)
    n_big = None if big is None else len(big)
    n_young = None if young is None else len(young)
    total = None if n_big is None and n_young is None else (n_big or 0) + (n_young or 0)
    earlier, xy = plant_xy_earlier(f)
    if closed_canopy(f) and earlier is not None:
        n = under_canopy(xy, f)
        col.metric(f"{label(earlier).split(' (')[0]} plants still under canopy", f"{n:,}",
                   f"{100 * n / len(xy):.0f}% of {len(xy):,}", delta_color="off",
                   help=f"The canopy has closed in {label(f)} ({S.site_summary(site, f)['green_cover_pct_of_land']:.0f}% of "
                        f"the land is green), so crowns touch and cannot be counted one by one. This counts the trees "
                        f"and young plants mapped in {label(earlier)} whose spot is green in {label(f)}.")
        return
    col.metric("Trees and young plants", "pending" if total is None else f"{total:,}",
               help=f"From the {label(f)} flight: {n_big or 0:,} larger trees + {n_young or 0:,} young "
                    "trees and seedlings. Uncalibrated estimate; see the Trees and young plants page.")


def kpis():
    plant = plantable_now()
    plant_ha = float(plant.sum() * site.grid.cell_ha)
    seedlings = planner.seedlings_needed(plant_ha, 3.0, "square", 0.15)["total"]
    summ_b = S.site_summary(site, flight_b)
    c = st.columns(4)
    plant_card(c[0], dry_flight)
    c[1].metric("Greenness score", f"{summ_a['exg_median']:.2f}" if summ_a["exg_median"] is not None else "-",
                None if flight_b == flight_a or summ_b["exg_median"] is None else
                f"{summ_a['exg_median'] - summ_b['exg_median']:+.2f} since {label(flight_b).split(' (')[0]}",
                help=f"Median Excess Green index of land in the {label(flight_a)} flight. Relative greenness from an "
                     "ordinary colour camera, not NDVI.")
    c[2].metric("Plantable area", f"{plant_ha:.1f} ha",
                help=f"Open ground in the {label(dry_flight)} flight, away from water and at least 1.5 m from any "
                     "detected tree or seedling.")
    c[3].metric("Seedlings needed", f"{seedlings:,}", help="To fill the plantable area at 3 x 3 m spacing, plus "
                "15% to replace seedlings that die. Change this in the Planting planner.")


def compare_slider(fa, fb, height=560):
    """Two drone images stacked; drag the handle to slide between them."""
    import base64
    import io

    from PIL import Image

    a_url, _ = get_rgb_overlay(site_key, fa, site, f"{site_key}-{fa}-{boundary_name}")
    b_url, _ = get_rgb_overlay(site_key, fb, site, f"{site_key}-{fb}-{boundary_name}")
    w, h = Image.open(io.BytesIO(base64.b64decode(a_url.split(",", 1)[1]))).size
    la, lb = label(fa).split(" (")[0], label(fb).split(" (")[0]
    html = f"""
<style>
  body {{ margin: 0; font-family: Inter, system-ui, -apple-system, Segoe UI, sans-serif; }}
  .cmp {{ position: relative; width: 100%; height: {height}px; background: #0f2419; border-radius: 16px;
          overflow: hidden; touch-action: none; user-select: none; cursor: ew-resize; }}
  .cmp img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; }}
  .cmp .top {{ clip-path: inset(0 0 0 50%); }}
  .bar {{ position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; margin-left: -1.5px; background: #fff;
          box-shadow: 0 0 10px rgba(0,0,0,.45); pointer-events: none; }}
  .knob {{ position: absolute; top: 50%; left: 50%; width: 44px; height: 44px; margin: -22px 0 0 -22px;
           border-radius: 50%; background: #fff; box-shadow: 0 4px 14px rgba(0,0,0,.35); display: flex;
           align-items: center; justify-content: center; color: #1f6b45; font-size: 18px; font-weight: 700;
           pointer-events: none; }}
  .tag {{ position: absolute; top: 14px; padding: 6px 12px; border-radius: 999px; font-size: 13px; font-weight: 700;
          background: rgba(15,36,25,.78); color: #fff; backdrop-filter: blur(4px); pointer-events: none; }}
  .tag.l {{ left: 14px; }} .tag.r {{ right: 14px; background: rgba(31,107,69,.9); }}
  .hint {{ position: absolute; bottom: 12px; left: 50%; transform: translateX(-50%); font-size: 12px;
           color: #e8f3ec; background: rgba(15,36,25,.6); padding: 4px 10px; border-radius: 999px; pointer-events: none; }}
</style>
<div class="cmp" id="cmp">
  <img src="{b_url}" alt="{lb}">
  <img class="top" id="upper" src="{a_url}" alt="{la}">
  <div class="bar" id="bar"></div><div class="knob" id="knob">&#8596;</div>
  <div class="tag l">{lb}</div><div class="tag r">{la}</div>
  <div class="hint">Drag to compare</div>
</div>
<script>
(function () {{
  const box = document.getElementById('cmp'), upper = document.getElementById('upper'),
        bar = document.getElementById('bar'), knob = document.getElementById('knob');
  function set(x) {{
    const r = box.getBoundingClientRect();
    const p = Math.max(0, Math.min(100, (x - r.left) / r.width * 100));
    upper.style.clipPath = `inset(0 0 0 ${{p}}%)`; bar.style.left = p + '%'; knob.style.left = p + '%';
  }}
  let drag = false;
  box.addEventListener('pointerdown', e => {{ drag = true; box.setPointerCapture(e.pointerId); set(e.clientX); }});
  box.addEventListener('pointermove', e => {{ if (drag) set(e.clientX); }});
  box.addEventListener('pointerup', () => drag = false);
  box.addEventListener('pointercancel', () => drag = false);
}})();
</script>"""
    st.components.v1.html(html, height=height + 4)
    st.markdown(f'<p class="pm-note">Left: {label(fb)}. Right: {label(fa)}. Drag the handle (or tap anywhere on '
                'the image) to slide between the two flights.</p>', unsafe_allow_html=True)


def map_tabs():
    if flight_a != flight_b:
        views = ["Slide to compare", label(flight_a), label(flight_b), "Change map"]
    else:
        views = [label(flight_a), "Change map"]
    view = st.segmented_control("Map view", views, default=views[0], key=f"view-{page}",
                                label_visibility="collapsed") or views[0]
    if view == "Slide to compare":
        compare_slider(flight_a, flight_b)
        return
    if view == "Change map":
        change_block(key=f"mc-{page}")
        return
    f = flight_a if view == label(flight_a) else flight_b
    m = base_map(site)
    add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), "Drone image")
    add_overlay(m, overlay("cover", (f, site_key, boundary_name), site), "Green cover", show=False, opacity=0.8)
    add_overlay(m, overlay("water", (site_key, boundary_name), site), "Water", show=False)
    add_plants(m, f)
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"map-{view}-{page}")
    st.markdown('<p class="pm-note">Tap the layers icon (top right of the map) to switch layers.</p>',
                unsafe_allow_html=True)


def change_block(key):
    ch = S.change_map(site.cover[flight_b], site.cover[flight_a])
    ch[site.water] = 255
    ca = site.grid.cell_ha
    gained, lost = (ch == 1).sum() * ca, (ch == 2).sum() * ca
    if S.season(flight_a) != S.season(flight_b):
        st.warning(f"{label(flight_b)} and {label(flight_a)} are from different seasons. Most of the change "
                   "shown is the rains greening or drying the grass, not planting or clearing. Compare flights "
                   "from the same season for real change.")
    c = st.columns(3)
    c[0].metric("Became green", f"{gained:.2f} ha")
    c[1].metric("Lost green cover", f"{lost:.2f} ha")
    c[2].metric("Net change", f"{gained - lost:+.2f} ha")
    m = base_map(site)
    add_overlay(m, get_rgb_overlay(site_key, flight_a, site, f"{site_key}-{flight_a}-{boundary_name}"), "Drone image", opacity=0.6)
    add_overlay(m, overlay("change", (flight_a, flight_b, site_key, boundary_name), site, ch), "Change")
    add_boundary(m, boundary_gdf)
    show_map(m, key=key)
    st.caption(f"Green = became green, red = lost green cover, from {label(flight_b)} to {label(flight_a)}. "
               f"A 0.5 m cell counts as green when at least {S.GREEN_CELL_PCT}% of it is green.")


def growth_chart():
    rows = [S.site_summary(site, f) for f in flights]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["flight"] + "-15")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["green_cover_pct_of_land"], mode="lines+markers",
                             name="Green cover % (drone)", line=dict(color="#2e8b57", width=3)))
    s2df = get_s2(site_key)
    if s2df is not None:
        from plantmore.s2 import monthly

        mo = monthly(s2df)
        fig.add_trace(go.Scatter(x=mo["month"], y=mo["ndvi"] * 100, mode="lines", name="Satellite NDVI x 100",
                                 line=dict(color="#7a9cc6", width=1.5), yaxis="y"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), title="Vegetation growth trend",
                      yaxis_title="%", legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, use_container_width=True)


def cover_donut():
    plant = plantable_now()
    ca = site.grid.cell_ha
    c = site.cover[flight_a]
    valid = np.isfinite(c)
    land = valid & ~site.water
    green = float(np.nansum(c[land]) / 100 * ca)
    water = float((site.water & valid).sum() * ca)
    plant_ha = float((plant & valid).sum() * ca)
    other = max(0.0, float(land.sum() * ca) - green - plant_ha)
    df = pd.DataFrame({"class": ["Green vegetation", "Plantable open ground", "Other open ground", "Water"],
                       "ha": [green, plant_ha, other, water]})
    fig = px.pie(df, names="class", values="ha", hole=0.55, title="Land cover",
                 color="class", color_discrete_map={"Green vegetation": "#2e8b57", "Plantable open ground": "#f5c400",
                                                    "Other open ground": "#c8b79a", "Water": "#1e78e6"})
    fig.update_traces(textinfo="percent", hovertemplate="%{label}: %{value:.2f} ha")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Green vegetation from {label(flight_a)}; plantable ground from {label(dry_flight)}.")


def page_overview():
    kpis()
    map_tabs()
    a, b = st.columns(2)
    with a:
        growth_chart()
    with b:
        cover_donut()


def page_map():
    f = flight_a
    m = base_map(site, 640)
    add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), f"Drone image {label(f)}")
    add_overlay(m, overlay("cover", (f, site_key, boundary_name), site), "Green cover", show=False, opacity=0.8)
    add_overlay(m, overlay("water", (site_key, boundary_name), site), "Water", show=False)
    add_overlay(m, plantable_overlay(), "Plantable ground", show=False)
    add_plants(m, f)
    add_boundary(m, boundary_gdf)
    show_map(m, key="map-full", height=640)
    st.caption("Use the layer list (top right) to switch layers on and off.")


def page_change():
    st.subheader("Change analysis")
    change_block(key="change-page")
    rows = [S.site_summary(site, f) for f in flights]
    st.dataframe(pd.DataFrame(rows)[["flight", "season", "land_ha", "water_ha", "green_cover_ha",
                                     "green_cover_pct_of_land", "exg_median"]].rename(columns=NICE), hide_index=True,
                 use_container_width=True)


def page_trees():
    st.subheader("Trees and young plants")
    f = st.selectbox("Flight", flights, index=flights.index(dry_flight), format_func=label)
    big, young = plants_for(f)
    if big is None and young is None:
        st.info("Tree detection has not run for this flight yet.")
        return
    if S.season(f) == "wet":
        st.warning("Wet-season flight: everything is green, so young plants merge with the grass and green "
                   "undergrowth looks like tree crowns. Use a dry-season flight for counts.")
    big = big if big is not None else pd.DataFrame(columns=["x", "y", "lon", "lat", "score", "crown_w_m", "crown_h_m"])
    young = young if young is not None else pd.DataFrame(columns=["x", "y", "lon", "lat", "crown_diameter_m"])
    land_ha = S.site_summary(site, f)["land_ha"]
    total = len(big) + len(young)
    earlier, xy = plant_xy_earlier(f)
    if closed_canopy(f) and earlier is not None:
        n = under_canopy(xy, f)
        st.info(f"**The canopy has closed in {label(f)}** ({S.site_summary(site, f)['green_cover_pct_of_land']:.0f}% "
                f"of the land is green). Crowns now touch, so plants can no longer be counted one by one: the "
                f"detections below are a minimum, not a fall in numbers. Of the {len(xy):,} trees and young plants "
                f"mapped in {label(earlier)}, **{n:,} ({100 * n / len(xy):.0f}%)** stand where the canopy is green "
                f"in {label(f)}. A true count needs a surface height model from the drone survey or field plots.")
        c = st.columns(4)
        c[0].metric(f"{label(earlier).split(' (')[0]} plants under canopy", f"{n:,}", f"{100 * n / len(xy):.0f}%",
                    delta_color="off")
        c[1].metric("Larger crowns detected (minimum)", f"{len(big):,}")
        c[2].metric("Separate young plants (minimum)", f"{len(young):,}")
        c[3].metric("Green cover of land", f"{S.site_summary(site, f)['green_cover_pct_of_land']:.0f}%")
    else:
        c = st.columns(4)
        c[0].metric("Larger trees", f"{len(big):,}", help="Crowns found by the tree detector (mostly over 1.5 m across).")
        c[1].metric("Young trees and seedlings", f"{len(young):,}" if get_young(site_key, f) is not None else "pending",
                    help="Small, round, strongly green crowns about 0.45-2.3 m across, found on the full-detail image.")
        c[2].metric("Total", f"{total:,}")
        c[3].metric("Per hectare of land", f"{total / land_ha:.0f}" if land_ha else "-")
    chm = get_chm(site_key, f"{site_key}-{boundary_name}")
    m = base_map(site, 560)
    add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), "Drone image")
    if chm is not None:
        add_overlay(m, chm_overlay((site_key, boundary_name), chm[0], chm[1]),
                    f"Tree height before planting ({chm_date(chm[2])}, Meta 1 m map)", show=False, opacity=0.8)
        add_tall_trees(m, chm[3], chm_date(chm[2]))
    add_plants(m, f, show=True)
    add_trees(m, big, show=False)
    add_boundary(m, boundary_gdf)
    show_map(m, key="trees-map", height=560)
    st.caption("Yellow = larger trees, pink = young trees and seedlings, drawn at their crown size. Zoom in to see "
               "individual plants. Turn on 'Larger trees' in the layer list to hover over a tree for its details; "
               "every plant's position is in the table below.")
    old_h = height_at(big[["x", "y"]].to_numpy(float), chm[0], chm[1]) if chm is not None and len(big) else np.full(len(big), np.nan)
    table = pd.concat([
        pd.DataFrame({"Type": "Larger tree", "Latitude": big["lat"], "Longitude": big["lon"],
                      "Crown across, east-west (m)": big["crown_w_m"], "Crown across, north-south (m)": big["crown_h_m"],
                      "Confidence": big["score"], "Height before planting, 2020 (m)": old_h}),
        pd.DataFrame({"Type": "Young tree or seedling", "Latitude": young["lat"], "Longitude": young["lon"],
                      "Crown across, east-west (m)": young["crown_diameter_m"],
                      "Crown across, north-south (m)": young["crown_diameter_m"], "Confidence": np.nan}),
    ], ignore_index=True)
    st.dataframe(table, hide_index=True, use_container_width=True, height=280)
    st.download_button("Download all plants with latitude and longitude (CSV)", table.to_csv(index=False),
                       f"plants_{site_key}_{f}.csv", "text/csv")
    if len(table):
        fig = px.histogram(table, x="Crown across, east-west (m)", color="Type", nbins=40, title="Crown size",
                           color_discrete_map={"Larger tree": "#d4b800", "Young tree or seedling": "#e040c0"})
        fig.update_yaxes(title_text="Number of plants")
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, use_container_width=True)
    if chm is not None:
        meta_section(chm, old_h)
    with st.expander("What do confidence and crown size mean?"):
        st.markdown(f"""
- **Confidence** (larger trees only) is how sure the tree detector is that a box is a tree crown, from 0 to 1.
  It is not an accuracy percentage. Only crowns with confidence {min_score:.1f} or more are counted, the usual
  cut-off for this detector (Weinstein et al. 2020).
- **Crown size** is the width of the crown seen from above, measured east-west and north-south. It is not the
  tree's height: height needs elevation data (a surface model), which these flights do not have.
- **Young trees and seedlings** are found separately on the full-detail (3 cm) image as small, round, strongly
  green crowns on open ground. Weeds of the same size and shape can be counted, and plants touching larger
  bushes are missed. Plants already counted as larger trees are not counted again.
- Counts are estimates until compared with hand counts in a few sample plots.
""")


def add_tall_trees(m, tops: pd.DataFrame, when: str):
    fg = folium.FeatureGroup(name=f"Tall trees before planting ({len(tops):,}, Meta 1 m map)", show=False)
    for r in tops.itertuples():
        folium.CircleMarker([r.lat, r.lon], radius=4, weight=1.5, color="#00e5ff", fill=True, fill_opacity=0.6,
                            tooltip=f"tree top about {r.height_m:.0f} m tall in {when}").add_to(fg)
    fg.add_to(m)


def meta_section(chm, old_h):
    a, g, info, tops = chm
    when = chm_date(info)
    st.markdown("**Individual tall trees from the Meta 1 m canopy height map**")
    st.warning(f"The Meta map over this site was made from satellite images taken on **{when}**, before the 2022 "
               "planting. It shows the trees that were already there, not the planted seedlings, and it cannot see "
               "plants under about 2 m. Use it as a 'before' picture.")
    ok = np.isfinite(old_h)
    pre = int((old_h[ok] >= 5).sum())
    c = st.columns(4)
    c[0].metric("Tall tree tops (5 m and over)", f"{len(tops):,}", help="Highest points of the canopy height map, "
                "at least 3 m apart. One point is roughly one large tree; clumps can hide several trees.")
    c[1].metric("Tallest", f"{np.nanmax(a):.0f} m")
    c[2].metric("Ground under trees over 5 m", f"{100 * np.nansum(a >= 5) / np.isfinite(a).sum():.0f}%")
    c[3].metric("Larger trees already there", f"{pre:,} of {int(ok.sum()):,}",
                help="Larger trees found by the drone whose spot already had canopy 5 m or taller in the Meta map: "
                     "probably older trees, not new planting.")
    with st.expander("How the Meta map is made and how far to trust it"):
        st.markdown(f"""
- Meta and the World Resources Institute estimated tree height for the whole world at 1 m from very high-resolution
  satellite photos, with a model trained on airborne laser (lidar) heights ({info.get('source', 'CHMv2')}).
- For the first version, the authors report an average error of about 2.8 m in tree height (Tolan et al. 2024).
  Errors are larger for single small trees, so the map is best for tall trees and for where canopy is.
- Tree tops here are local high points of the map, at least 5 m tall and 3 m apart. Neighbouring crowns of the same
  height can merge into one point.
- 'Height before planting' in the table below is the tallest map value within 2 m of each larger tree.
""")


def page_zones():
    st.subheader("Management zones")
    zf = st.file_uploader("Upload the department's zone map (zipped shapefile, GeoJSON or KML)",
                          type=["zip", "geojson", "json", "kml", "gpkg"])
    if zf is None:
        st.info("The department's official management zones have not been added yet. Until then the site is "
                f"split into temporary {BLOCK_M} m square blocks so the figures can be read by area. These blocks "
                "are not the department's zones.")
    size = BLOCK_M
    zones = zones_for(site, size, zf)
    zid = S.zone_raster(zones, site.grid)
    plant = plantable_now()
    txy = all_plant_xy(dry_flight)
    tab = S.zone_table(zones, zid, site.grid, site.cover[flight_a], site.water, plant,
                       planner.seedlings_per_ha(3.0), 0.15, trees_xy=txy if len(txy) else None)
    m = base_map(site, 480)
    add_overlay(m, get_rgb_overlay(site_key, flight_a, site, f"{site_key}-{flight_a}-{boundary_name}"), "Drone image")
    add_overlay(m, plantable_overlay(), "Plantable ground", show=False)
    add_boundary(m, boundary_gdf, zones=zones)
    show_map(m, key="zones-map", height=480)
    st.dataframe(tab.rename(columns=NICE), hide_index=True, use_container_width=True)
    st.caption(f"Green cover from {label(flight_a)}; plantable ground, trees and young plants from "
               f"{label(dry_flight)}; seedlings at 3 x 3 m plus 15%. Change spacing in the Planting planner. "
               + ("Zones: uploaded map." if zf is not None else "Zones: temporary blocks, not official."))
    st.download_button("Download zone table (CSV)", tab.rename(columns=NICE).to_csv(index=False), f"zones_{site_key}.csv", "text/csv")


def page_planner():
    st.subheader("Planting planner")
    st.info("**What this page does.** It finds open ground where new trees could still go, and works out how many "
            "seedlings that needs. 1) It takes the latest dry-season flight, when grass is brown and open ground "
            "is easy to see. 2) It removes water plus a safety strip, and the ground around every tree and seedling "
            "already detected. 3) It multiplies the remaining area by the planting density for your spacing "
            "and adds extra to replace seedlings that die. "
            "Example: 2 ha at 3 x 3 m = 2,222 seedlings, plus 15% = 2,556 to order.")
    if not has_dry:
        st.warning("No dry-season flight yet: grass is green in the wet season, so open ground is underestimated.")
    c = st.columns(3)
    species = c[0].text_input("Species", "Species to plant")
    spacing = c[1].selectbox("Spacing", SPACINGS, index=SPACINGS.index(3.0),
                             format_func=lambda v: f"{v:g} x {v:g} m")
    layout = c[2].selectbox("Layout", ["square", "triangular"],
                            format_func=lambda v: {"square": "Square rows", "triangular": "Triangular (offset rows)"}[v])
    gap = spacing * PLANT_GAP_FRACTION
    plant = plantable_now(OPEN_MAX_PCT, WATER_BUFFER_M, plant_gap_m=gap)
    plant_ha = float(plant.sum() * site.grid.cell_ha)
    need = planner.seedlings_needed(plant_ha, spacing, layout, REPLACEMENTS)
    k = st.columns(4)
    k[0].metric("Plantable area", f"{plant_ha:.2f} ha")
    k[1].metric("Seedlings per ha", f"{need['per_ha']:,}")
    k[2].metric("Seedlings to plant", f"{need['base']:,}")
    k[3].metric(f"Total incl. {REPLACEMENTS:.0%} extra", f"{need['total']:,}")
    st.markdown(f'<p class="pm-note">Settings used: open ground = less than {OPEN_MAX_PCT}% green in the '
                f'{label(dry_flight)} flight · at least {WATER_BUFFER_M} m from water · at least {gap:g} m (half the '
                f'spacing) from any tree or seedling already there · patches of 100 m² or more · {REPLACEMENTS:.0%} '
                f'extra seedlings to replace losses.</p>', unsafe_allow_html=True)
    zones = S.grid_zones(boundary_gdf, size_m=BLOCK_M)
    zid = S.zone_raster(zones, site.grid)
    tab = S.zone_table(zones, zid, site.grid, site.cover[dry_flight], site.water, plant,
                       planner.seedlings_per_ha(spacing, layout), REPLACEMENTS)
    tab = tab[tab["plantable_ha"] > 0][["zone", "plantable_ha", "seedlings"]].rename(columns=NICE)
    m = base_map(site, 460)
    add_overlay(m, get_rgb_overlay(site_key, dry_flight, site, f"{site_key}-{dry_flight}-{boundary_name}"), "Drone image")
    add_overlay(m, plantable_overlay(OPEN_MAX_PCT, WATER_BUFFER_M, gap), "Plantable ground")
    add_plants(m, dry_flight)
    add_boundary(m, boundary_gdf, zones=zones)
    show_map(m, key="planner-map", height=460)
    st.dataframe(tab, hide_index=True, use_container_width=True)
    st.download_button("Download planting plan (CSV)", tab.assign(Species=species, **{"Spacing (m)": spacing}, Layout=layout)
                       .to_csv(index=False), f"planting_plan_{site_key}.csv", "text/csv")
    st.caption(f"Yellow on the map = plantable ground. Blocks are temporary {BLOCK_M} m squares, not the "
               "department's zones. Roads, paths and very small seedlings the detector missed are not removed: "
               "check on the map before ordering seedlings.")


def page_satellite():
    st.subheader("Vegetation trend (Sentinel-2)")
    df = get_s2(site_key)
    if df is None:
        st.info("The satellite series has not been downloaded yet. It updates weekly.")
        return
    from plantmore.s2 import monthly

    mo = monthly(df)
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["date"], y=d["ndvi"], mode="markers", name="Clear scene",
                             marker=dict(size=4, color="#9bb7d4")))
    fig.add_trace(go.Scatter(x=mo["month"], y=mo["ndvi"], mode="lines", name="Monthly median",
                             line=dict(color="#2e8b57", width=2.5)))
    for f in flights:
        fig.add_vline(x=pd.Timestamp(f + "-15").timestamp() * 1000, line_dash="dot", line_color="#888")
    fig.update_layout(height=380, yaxis_title="NDVI", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)
    from plantmore.s2 import seasonal

    st.markdown("**Same season, year by year**")
    sea = seasonal(df)
    sea = sea.assign(season=sea["season"].map({"wet": "Rainy season (Apr-Oct)", "dry": "Dry season (Nov-Mar)"}))
    fig2 = px.bar(sea, x="year", y="ndvi", color="season", barmode="group", text="ndvi",
                  color_discrete_map={"Dry season (Nov-Mar)": "#c8a165", "Rainy season (Apr-Oct)": "#2e8b57"},
                  category_orders={"season": ["Rainy season (Apr-Oct)", "Dry season (Nov-Mar)"]},
                  labels={"ndvi": "Median NDVI", "year": "Year", "season": "", "n_dates": "Clear dates"},
                  hover_data={"n_dates": True})
    fig2.update_xaxes(dtick=1)
    fig2.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_range=[0, 1],
                       legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("NDVI swings every year between the rains (Apr-Oct, high) and the dry season (Nov-Mar, low), which "
               "is why the line above looks erratic. Comparing the same season each year shows the real trend. "
               "Each year shows its rainy season, then the dry season that follows (Nov of that year to Mar of the "
               "next). Few cloud-free scenes exist in the rains, so those bars rest on fewer dates (hover to see "
               "how many). The latest dry season is still in progress.")

    ndvi_maps()

    st.markdown("**Satellite and drone at the drone flight dates**")
    rows = []
    for f in flights:
        t0 = pd.Timestamp(f + "-15")
        near = d[(d["date"] - t0).abs() <= pd.Timedelta(days=45)]
        rows.append({"Flight": label(f), "Drone green cover (% of land)": S.site_summary(site, f)["green_cover_pct_of_land"],
                     "Satellite NDVI (within 45 days)": round(float(near["ndvi"].median()), 2) if len(near) else None,
                     "Satellite dates used": len(near)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Both go down in the dry season and up in the rains, so they agree in direction. They measure "
               "different things: drone green cover is the share of ground that looks green at 10 cm; satellite "
               "NDVI is how much healthy leaf there is in each 10 m square, using near-infrared light.")

    c = st.columns(3)
    c[0].metric("Clear scenes", f"{len(df):,}")
    c[1].metric("Latest", f"{df['ndvi'].iloc[-1]:.2f}", help=str(df["date"].iloc[-1]))
    c[2].metric("Period", f"{df['date'].iloc[0][:4]}-{df['date'].iloc[-1][:4]}")
    st.caption("Mean NDVI of clear land inside the site boundary (10 m pixels; clouds, shadow and water removed; "
               f"scenes below NDVI {0.05} dropped as likely haze). "
               "Dotted lines mark drone flights. This shows the whole site's greening and drying, not individual trees.")


def ndvi_maps():
    """NDVI maps from Sentinel-2 around flight A and flight B, and the change between them."""
    st.markdown("**NDVI maps at the drone flight dates**")
    na = get_ndvi(site_key, flight_a, f"{site_key}-{boundary_name}")
    nb = get_ndvi(site_key, flight_b, f"{site_key}-{boundary_name}")
    if na is None and nb is None:
        st.info("The NDVI maps for the flight dates have not been made yet. They are made automatically with the "
                "weekly satellite update.")
        return
    views = [f"NDVI {label(flight_a)}"]
    if flight_b != flight_a:
        views += [f"NDVI {label(flight_b)}", "NDVI change"]
    view = st.segmented_control("NDVI view", views, default=views[0], key="ndvi-view",
                                label_visibility="collapsed") or views[0]
    c = st.columns(3)
    for col, f, n in ((c[0], flight_a, na), (c[1], flight_b, nb)) if flight_b != flight_a else ((c[0], flight_a, na),):
        col.metric(f"Mean NDVI, {label(f).split(' (')[0]}",
                   f"{np.nanmean(n[0]):.2f}" if n is not None and np.isfinite(n[0]).any() else "-",
                   help=None if n is None else f"Median of {n[2].get('n_scenes', '?')} clear Sentinel-2 scenes "
                   f"between {n[2].get('window', ['?', '?'])[0]} and {n[2].get('window', ['?', '?'])[1]}.")
    m = base_map(site)
    if view == "NDVI change":
        if na is None or nb is None:
            st.info("NDVI change needs maps for both flights.")
            return
        d = na[0] - nb[0]
        c[2].metric("Mean NDVI change", f"{np.nanmean(d):+.2f}")
        add_overlay(m, ndvi_overlay(("chg", flight_a, flight_b, site_key, boundary_name), d, na[1], True),
                    f"NDVI change, {label(flight_b).split(' (')[0]} to {label(flight_a).split(' (')[0]}", opacity=0.85)
    else:
        f, n = (flight_a, na) if view == views[0] else (flight_b, nb)
        if n is None:
            st.info(f"No NDVI map for {label(f)} yet.")
            return
        add_overlay(m, ndvi_overlay(("ndvi", f, site_key, boundary_name), n[0], n[1]), f"Satellite NDVI {label(f)}",
                    opacity=0.85)
        if n[2].get("n_scenes", 0) < 3:
            st.warning(f"Only {n[2].get('n_scenes', 0)} clear satellite scene(s) near {label(f)} (rainy-season "
                       "cloud), so this map is less reliable than the others.")
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"ndvi-map-{view}", height=440)
    if view == "NDVI change":
        legend_bar(render.CHANGE_RAMP, "-0.3 (less green)", "+0.3 (greener)", "NDVI change")
    else:
        legend_bar(render.NDVI_RAMP, "0 (bare / dry)", "0.9 (dense green leaf)", "NDVI")
    st.caption("Each map is the median of the clear Sentinel-2 scenes within about 45 days of the drone flight, "
               "10 m pixels (each square is 10 x 10 m, so it shows patches, not single trees). Clouds, shadow and "
               "open water (from the drone water map) are removed. Compare flights from the same season: the rains raise NDVI everywhere.")


def plants_table(flight) -> pd.DataFrame:
    big, young = plants_for(flight)
    parts = []
    if big is not None and len(big):
        parts.append(pd.DataFrame({"Type": "Larger tree", "Latitude": big["lat"], "Longitude": big["lon"],
                                   "Crown across, east-west (m)": big["crown_w_m"],
                                   "Crown across, north-south (m)": big["crown_h_m"], "Confidence": big["score"]}))
    if young is not None and len(young):
        parts.append(pd.DataFrame({"Type": "Young tree or seedling", "Latitude": young["lat"], "Longitude": young["lon"],
                                   "Crown across, east-west (m)": young["crown_diameter_m"],
                                   "Crown across, north-south (m)": young["crown_diameter_m"], "Confidence": np.nan}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["Type", "Latitude", "Longitude", "Crown across, east-west (m)", "Crown across, north-south (m)", "Confidence"])


def zones_now() -> pd.DataFrame:
    zones = S.grid_zones(boundary_gdf, size_m=BLOCK_M)
    zid = S.zone_raster(zones, site.grid)
    txy = all_plant_xy(dry_flight)
    tab = S.zone_table(zones, zid, site.grid, site.cover[flight_a], site.water, plantable_now(),
                       planner.seedlings_per_ha(3.0), REPLACEMENTS, trees_xy=txy if len(txy) else None)
    return tab.rename(columns=NICE)


def kpi_values():
    plant_ha = float(plantable_now().sum() * site.grid.cell_ha)
    seed = planner.seedlings_needed(plant_ha, 3.0, "square", REPLACEMENTS)["total"]
    big, young = plants_for(dry_flight)
    total = (0 if big is None else len(big)) + (0 if young is None else len(young))
    first = ("Trees and young plants", f"{total:,}")
    earlier, xy = plant_xy_earlier(dry_flight)
    if closed_canopy(dry_flight) and earlier is not None:
        first = (f"{label(earlier).split(' (')[0]} plants under canopy", f"{under_canopy(xy, dry_flight):,}")
    return [first, ("Greenness score", f"{summ_a['exg_median']:.2f}"),
            ("Plantable area", f"{plant_ha:.1f} ha"), ("Seedlings (3 x 3 m + 15%)", f"{seed:,}")]


def build_package() -> bytes:
    from datetime import date as _date

    from plantmore import export as E

    g = site.grid
    ch = S.change_map(site.cover[flight_b], site.cover[flight_a]).astype("uint8")
    ch[site.water | ~site.inside] = 255
    files = {
        f"green_cover_{flight_a}.tif": E.geotiff_bytes(E.cover_layer(np.where(site.inside, site.cover[flight_a], np.nan)),
                                                       g.transform, g.crs, 255, ["green cover %"]),
        "water.tif": E.geotiff_bytes(site.water.astype("uint8"), g.transform, g.crs, None, ["water"]),
        "plantable.tif": E.geotiff_bytes(plantable_now().astype("uint8"), g.transform, g.crs, None, ["plantable"]),
        f"change_{flight_b}_to_{flight_a}.tif": E.geotiff_bytes(ch, g.transform, g.crs, 255, ["change"]),
        "boundary.geojson": boundary_gdf.to_crs(4326).to_json(),
        "zones.csv": zones_now().to_csv(index=False),
    }
    if flight_b != flight_a:
        files[f"green_cover_{flight_b}.tif"] = E.geotiff_bytes(
            E.cover_layer(np.where(site.inside, site.cover[flight_b], np.nan)), g.transform, g.crs, 255, ["green cover %"])
    exg = RESULTS / site_key / flight_a / "greenness_exg_app.tif"
    if exg.exists():
        files[f"greenness_{flight_a}.tif"] = exg.read_bytes()
    pt = plants_table(dry_flight)
    files[f"plants_{dry_flight}.csv"] = pt.to_csv(index=False)
    files[f"plants_{dry_flight}.geojson"] = E.plants_geojson(pt)
    for f in {flight_a, flight_b}:
        p = RESULTS / site_key / f / "s2_ndvi.tif"
        if p.exists():
            files[f"ndvi_{f}.tif"] = p.read_bytes()
    for name in ("meta_chm.tif", "meta_treetops.csv"):
        p = RESULTS / site_key / name
        if p.exists():
            files[f"before_planting_2020_{name}"] = p.read_bytes()
    readme = E.README.format(site=site_title(site_key), fa=flight_a, fb=flight_b, dry=dry_flight,
                             today=_date.today().isoformat(), crs=g.crs, res=g.res)
    readme += ("- before_planting_2020_meta_chm.tif / ..._meta_treetops.csv : Meta/WRI 1 m canopy height (m) and tall "
               "tree tops, from satellite images of Jan 2020 (before planting)\n")
    return E.data_package(files, readme)


def bulletin_zones() -> pd.DataFrame:
    z = zones_now().sort_values("Plantable (ha)", ascending=False)
    keep = [c for c in ["Zone", "Land (ha)", "Green cover (%)", "Plantable (ha)", "Seedlings", "Trees"] if c in z.columns]
    return z[keep]


def build_bulletin() -> bytes:
    from plantmore import export as E

    rgb = S.read_on_grid(RESULTS / site_key / flight_a / "rgb_display.tif", site.grid, bands=[1, 2, 3])
    rgb[:, ~site.inside] = np.nan
    ch = S.change_map(site.cover[flight_b], site.cover[flight_a])
    ch[site.water | ~site.inside] = 255
    big, young = plants_for(flight_a)
    ndvi = {}
    for k, f in (("a", flight_a), ("b", flight_b)):
        n = get_ndvi(site_key, f, f"{site_key}-{boundary_name}")
        ndvi[k] = None
        if n is not None:
            ndvi[k] = S.read_on_grid(RESULTS / site_key / f / "s2_ndvi.tif", site.grid, resampling="nearest")
            ndvi[k][~site.inside] = np.nan
    info = {"site": site_title(site_key), "flight_a": label(flight_a), "flight_b": label(flight_b),
            "dry_flight": label(dry_flight), "kpis": kpi_values(),
            "notes": [f"Tree and seedling counts from {label(dry_flight)}; uncalibrated until checked in field plots.",
                      f"Plantable ground: under {OPEN_MAX_PCT}% green, {WATER_BUFFER_M} m from water, 1.5 m from "
                      "detected plants; roads and paths not removed.",
                      "Greenness is Excess Green from an ordinary colour camera, not NDVI.",
                      "Satellite NDVI: Sentinel-2 median within about 45 days of each flight, 10 m pixels.",
                      f"Zones are temporary {BLOCK_M} m blocks until the department's zones are added."],
            "refs": ["Woebbecke et al. 1995, Trans. ASAE 38:259 (Excess Green)",
                     "Weinstein et al. 2020, Methods Ecol. Evol. 11:1743 (DeepForest)",
                     "Tucker 1979, Remote Sens. Environ. 8:127 (NDVI)",
                     "Drusch et al. 2012, Remote Sens. Environ. 120:25 (Sentinel-2)"]}
    pdf = E.bulletin_pdf(info, rgb, site.grid,
                         None if big is None else big[["x", "y"]].to_numpy(float),
                         None if young is None else young[["x", "y"]].to_numpy(float),
                         ch, plantable_now(), bulletin_zones(), ndvi)
    del rgb
    release_memory()
    return pdf


def page_downloads():
    st.subheader("Downloads")
    st.markdown(f"Files for **{site_title(site_key)}**, main flight **{label(flight_a)}**, compared with "
                f"**{label(flight_b)}** (change these in the sidebar).")
    key = (site_key, boundary_name, flight_a, flight_b)
    a, b = st.columns(2)
    with a:
        st.markdown("**Field bulletin (PDF, 2 pages)**")
        st.caption("Key figures, drone map with trees, young plants and plantable ground, change map, satellite NDVI "
                   "maps, zone table and notes. Ready to print or share.")
        if st.session_state.get("pdf_key") != key:
            if st.button("Prepare the PDF bulletin", type="primary", key="mk-pdf"):
                with st.spinner("Drawing the maps..."):
                    st.session_state["pdf"] = build_bulletin()
                    st.session_state["pdf_key"] = key
                st.rerun()
        else:
            st.download_button("Download the PDF bulletin", st.session_state["pdf"],
                               f"PlantMore_bulletin_{site_key}_{flight_a}.pdf", "application/pdf", type="primary")
    with b:
        st.markdown("**Map data package (zip)**")
        st.caption("GeoTIFF maps (green cover, water, plantable ground, change, satellite NDVI, tree height before "
                   "planting), every plant with latitude and longitude (CSV and GeoJSON), zone table and site "
                   "boundary. Opens in QGIS or ArcGIS.")
        if st.session_state.get("zip_key") != key:
            if st.button("Prepare the data package", key="mk-zip"):
                with st.spinner("Packing the maps..."):
                    st.session_state["zip"] = build_package()
                    st.session_state["zip_key"] = key
                st.rerun()
        else:
            st.download_button("Download the data package", st.session_state["zip"],
                               f"PlantMore_data_{site_key}_{flight_a}.zip", "application/zip")
    st.markdown("**Single files**")
    pt = plants_table(dry_flight)
    c = st.columns(3)
    c[0].download_button(f"Plants, {label(dry_flight).split(' (')[0]} (CSV)", pt.to_csv(index=False),
                         f"plants_{site_key}_{dry_flight}.csv", "text/csv")
    c[1].download_button("Zone table (CSV)", zones_now().to_csv(index=False), f"zones_{site_key}.csv", "text/csv")
    s2 = RESULTS / site_key / "s2_ndvi.csv"
    if s2.exists():
        c[2].download_button("Satellite NDVI series (CSV)", s2.read_bytes(), f"ndvi_series_{site_key}.csv", "text/csv")
    st.caption("All maps use UTM zone 31N (EPSG:32631). Counts and areas are estimates until checked against "
               "field plots.")


def page_add_site():
    from plantmore.sites import commit_files, package_zip, parse_drive_link, site_files

    st.subheader("Add a site")
    st.markdown("Add another plantation with its boundary and a link to its drone images. Processing runs "
                "automatically on GitHub (usually under an hour per flight), then the site appears in the "
                "Plantation list.")
    with st.form("add-site"):
        title = st.text_input("Site name", placeholder="e.g. Botanical Garden teak block")
        link = st.text_input("Link to the drone images (Google Drive)",
                             placeholder="https://drive.google.com/drive/folders/...",
                             help="A Drive folder with one orthomosaic (GeoTIFF) per flight, with the month and year "
                                  "in the folder or file name (e.g. 'March_2026'), or a link to a single GeoTIFF. "
                                  "Share it as 'Anyone with the link can view'.")
        c = st.columns(2)
        year = c[0].selectbox("Flight year (single image only)", list(range(2015, 2031))[::-1],
                              index=list(range(2015, 2031))[::-1].index(2026))
        month = c[1].selectbox("Flight month (single image only)", list(range(1, 13)), format_func=lambda m: MONTHS[m - 1])
        bfile = st.file_uploader("Site boundary (optional): zipped shapefile, KML/KMZ, GeoJSON or GeoPackage",
                                 type=["zip", "kml", "kmz", "geojson", "json", "gpkg"])
        go_ = st.form_submit_button("Check and add site", type="primary")
    if not go_:
        return
    try:
        kind, _ = parse_drive_link(link)
        geojson = None
        if bfile is not None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / bfile.name
                p.write_bytes(bfile.getvalue())
                b = load_boundary(p)
            geojson = b.to_crs(4326).to_json()
            st.success(f"Boundary read: {b['area_ha'].iloc[0]:.2f} ha.")
        slug, files = site_files(title, link, geojson, f"{year}-{month:02d}" if kind == "file" else None)
    except Exception as e:
        st.error(f"Please check the details: {e}")
        return
    existing = {p.name for p in (ROOT / "sites").glob("*")} | {p.name for p in RESULTS.glob("*")}
    if slug in existing:
        st.error(f"A site called '{slug}' already exists. Choose another name.")
        return
    token, repo = None, None
    try:
        token, repo = st.secrets["github"]["token"], st.secrets["github"]["repo"]
    except Exception:
        pass
    if token and repo:
        try:
            commit_files(files, repo, token, f"Add site {title}")
            st.success(f"Site '{title}' added. Processing has started; it appears in the Plantation list when done.")
        except Exception as e:
            st.error(f"Could not save the site to GitHub ({e}). Use the download below instead.")
            token = None
    if not (token and repo):
        st.download_button("Download the site folder (zip)", package_zip(files), f"site_{slug}.zip", "application/zip",
                           type="primary")
        st.markdown(f"""
**To start processing** (anyone with write access to the repository can do this):
1. Unzip the file. It contains a folder `sites/{slug}`.
2. On GitHub, open the repository, click **Add file → Upload files**, and drag the **`sites`** folder in.
3. Click **Commit changes**. Processing starts automatically.

*To skip these steps in future, the repository owner can add a GitHub token in the app's Streamlit secrets
(see the README).*
""")


REFERENCES = [
    ("Woebbecke, D. M., Meyer, G. E., Von Bargen, K., & Mortensen, D. A. (1995). Color indices for weed "
     "identification under various soil, residue, and lighting conditions. Transactions of the ASAE, 38(1), 259-269.",
     "10.13031/2013.27838", "Excess Green index (green cover, greenness score, seedlings)"),
    ("Meyer, G. E., & Neto, J. C. (2008). Verification of color vegetation indices for automated crop imaging "
     "applications. Computers and Electronics in Agriculture, 63(2), 282-293.",
     "10.1016/j.compag.2008.03.009", "Use and limits of colour vegetation indices"),
    ("Gitelson, A. A., Kaufman, Y. J., Stark, R., & Rundquist, D. (2002). Novel algorithms for remote estimation of "
     "vegetation fraction. Remote Sensing of Environment, 80(1), 76-87.",
     "10.1016/S0034-4257(01)00289-9", "VARI, an alternative RGB index computed by the code"),
    ("Weinstein, B. G., Marconi, S., Bohlman, S., Zare, A., & White, E. (2019). Individual tree-crown detection in "
     "RGB imagery using semi-supervised deep learning neural networks. Remote Sensing, 11(11), 1309.",
     "10.3390/rs11111309", "Tree crown detection model"),
    ("Weinstein, B. G., Marconi, S., Aubry-Kientz, M., Vincent, G., Senyondo, H., & White, E. P. (2020). DeepForest: "
     "A Python package for RGB deep learning tree crown delineation. Methods in Ecology and Evolution, 11(12), "
     "1743-1751.", "10.1111/2041-210X.13472", "Larger trees (DeepForest software and confidence score)"),
    ("Buters, T., Belton, D., & Cross, A. (2019). Seed and seedling detection using unmanned aerial vehicles and "
     "automated image classification in the monitoring of ecological recovery. Drones, 3(3), 53.",
     "10.3390/drones3030053", "Detecting seedlings from drone RGB imagery"),
    ("Tucker, C. J. (1979). Red and photographic infrared linear combinations for monitoring vegetation. "
     "Remote Sensing of Environment, 8(2), 127-150.", "10.1016/0034-4257(79)90013-0", "NDVI"),
    ("Drusch, M., et al. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. "
     "Remote Sensing of Environment, 120, 25-36.", "10.1016/j.rse.2011.11.026", "Sentinel-2 imagery"),
    ("Main-Knorn, M., Pflug, B., Louis, J., Debaecker, V., Müller-Wilm, U., & Gascon, F. (2017). Sen2Cor for "
     "Sentinel-2. Proc. SPIE 10427, Image and Signal Processing for Remote Sensing XXIII.",
     "10.1117/12.2278218", "Cloud, shadow and water mask (scene classification)"),
    ("Tolan, J., et al. (2024). Very high resolution canopy height maps from RGB imagery "
     "using self-supervised vision transformer and convolutional decoder trained on aerial lidar. Remote Sensing of "
     "Environment, 300, 113888.", "10.1016/j.rse.2023.113888", "Meta 1 m canopy height map (tree height before planting)"),
    ("Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014). Good practices "
     "for estimating area and assessing accuracy of land change. Remote Sensing of Environment, 148, 42-57.",
     "10.1016/j.rse.2014.02.015", "Planned accuracy assessment"),
]
WEB_SOURCES = [
    ("ESA. Sentinel-2 Level-2A algorithms and products: processing baseline 04.00 offset (BOA_ADD_OFFSET).",
     "https://sentinel.esa.int/web/sentinel/technical-guides/sentinel-2-msi/level-2a-algorithms-products",
     "Removing the +1000 offset from scenes after 25 Jan 2022"),
    ("Microsoft Planetary Computer: Sentinel-2 Level-2A collection.",
     "https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a", "Source of the satellite scenes"),
    ("Meta and World Resources Institute. High Resolution Canopy Height Maps, version 2 (AWS Open Data).",
     "https://registry.opendata.aws/dataforgood-fb-forestsv2/", "Tree height before planting (1 m)"),
    ("DeepForest pre-trained tree model (weecology/deepforest-tree).",
     "https://huggingface.co/weecology/deepforest-tree", "Model weights used"),
]


def references_block():
    st.markdown("**References**")
    for text, doi, use in REFERENCES:
        st.markdown(f"- {text} [https://doi.org/{doi}](https://doi.org/{doi.replace('(', '%28').replace(')', '%29')}) "
                    f"*Used for: {use}.*")
    st.markdown("**Data and software sources**")
    for text, url, use in WEB_SOURCES:
        st.markdown(f"- {text} [{url}]({url}) *Used for: {use}.*")


def page_about():
    st.subheader("About and methods")
    st.markdown(f"""
**What the app shows**

- **Green cover**: share of land covered by any green vegetation (trees, shrubs, grass), from the drone images
  at 10 cm. Water is excluded. A pixel is green when its Excess Green index (2G - R - B over R + G + B) is above 0.05.
- **Greenness score**: median Excess Green of the land. It is a relative score from an ordinary colour camera,
  not NDVI, which needs a near-infrared camera.
- **Water**: grey, smooth, unsaturated areas found in at least half of the flights.
- **Larger trees**: crowns found with DeepForest, a pre-trained deep-learning crown detector, on 10 cm images.
  Each has a confidence score (0-1) for how sure the detector is.
- **Young trees and seedlings**: small, round, strongly green crowns (about 0.45-2.3 m across) found on the
  full-detail 3 cm image. Both counts are reliable in dry-season flights and uncalibrated until checked
  against hand counts. Crown size is width seen from above, not height.
- **Change**: 0.5 m cells that became green or lost green cover between two flights. Compare flights from the
  same season; otherwise rainfall dominates.
- **Plantable ground**: open ground in a dry-season flight (when grass is brown), away from water and from every
  detected tree or seedling. Roads, paths and buildings inside the boundary are not separated yet.
- **Seedlings**: square spacing s gives 10,000 / s² per hectare (3 x 3 m = 1,111); triangular gives
  10,000 / (0.866 x s²); plus an allowance for replacing seedlings that die.
- **Vegetation trend**: Sentinel-2 NDVI (10 m), updated weekly. Compare the same season each year: the
  dry-season/rainy-season swing is larger than the year-to-year change.
- **Satellite NDVI maps**: for each drone flight, the median NDVI of clear Sentinel-2 scenes within about 45 days,
  at 10 m. The change map subtracts the two. They show patches of greening or drying, not single trees.
- **Tree height before planting**: the Meta and World Resources Institute 1 m canopy height map. Over this site
  it comes from satellite images of January 2020, so it shows the trees that stood before the 2022 planting and
  cannot see seedlings. Tall tree tops are its local high points, 5 m or taller and 3 m apart.
- **Species**: not identified. An ordinary colour camera cannot reliably tell species apart without labelled
  examples of each species from the field.

**Data**: drone orthomosaics (RGB, 2-4 cm) from the project's Google Drive folder, processed automatically
when a new flight is added. Sentinel-2 Level-2A from Microsoft Planetary Computer.

**Settings fixed in the app**: tree confidence {MIN_SCORE}; open ground = less than {OPEN_MAX_PCT}% green;
{WATER_BUFFER_M} m from water; half a spacing from existing plants; {REPLACEMENTS:.0%} extra seedlings;
temporary {BLOCK_M} m blocks until the department's zones are added. The green threshold (Excess Green above 0.05)
and the seedling size and shape limits are site parameters for this imagery, not values from the references
below; their accuracy is measured against field counts.
""")
    references_block()
    rows = [site.summaries[f] for f in flights]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


{
    "Overview": page_overview, "Map": page_map, "Change analysis": page_change, "Trees and young plants": page_trees,
    "Management zones": page_zones, "Planting planner": page_planner, "Vegetation trend": page_satellite,
    "Downloads": page_downloads, "Add a site": page_add_site, "About and methods": page_about,
}[page]()
st.markdown('<div class="pm-foot">PlantMore · drone imagery analysed with open methods (see About and methods for '
            'references) · counts are estimates until checked against field plots.</div>', unsafe_allow_html=True)
release_memory()
