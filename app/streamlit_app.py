"""GeoForest - geospatial forest monitoring (Streamlit web app).

Run locally:  streamlit run app/streamlit_app.py
Reads the results the workflow writes to results/<site>/.
"""

from __future__ import annotations

import io
import json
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
import plotly.io as pio  # noqa: E402

# readable charts: larger, darker text everywhere (feedback: labels were too small)
pio.templates["geoforest"] = go.layout.Template(layout=dict(
    font=dict(size=15, color="#1d2b20"), title=dict(font=dict(size=17, color="#14261a")),
    xaxis=dict(title=dict(font=dict(size=15)), tickfont=dict(size=14, color="#1d2b20")),
    yaxis=dict(title=dict(font=dict(size=15)), tickfont=dict(size=14, color="#1d2b20")),
    legend=dict(font=dict(size=14)), hoverlabel=dict(font=dict(size=14))))
pio.templates.default = "plotly_white+geoforest"


def _readable(fig):
    """Streamlit's chart theme overrides template fonts, so set them on the figure itself."""
    try:
        fig.update_layout(font=dict(size=15, color="#1d2b20"), legend=dict(font=dict(size=14)),
                          hoverlabel=dict(font=dict(size=14)))
        if fig.layout.title and fig.layout.title.text:
            fig.update_layout(title=dict(font=dict(size=17, color="#14261a")))
        fig.update_xaxes(tickfont=dict(size=14, color="#1d2b20"), title_font=dict(size=15, color="#1d2b20"))
        fig.update_yaxes(tickfont=dict(size=14, color="#1d2b20"), title_font=dict(size=15, color="#1d2b20"))
        fig.update_traces(textfont=dict(size=14), selector=dict(type="bar"))
    except Exception:
        pass
    return fig


import streamlit as st  # noqa: E402

_st_plotly_chart = st.plotly_chart


def _plotly_chart(fig, *a, **k):
    return _st_plotly_chart(_readable(fig), *a, **k)


st.plotly_chart = _plotly_chart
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
from plantmore.mapframe import add_frame  # noqa: E402

RESULTS = Path(os.environ.get("GEOFOREST_RESULTS") or ROOT / "results")
DEFAULT_SITE = "awba"
SITE_NAMES = {"awba": "Awba Dam Watershed, University of Ibadan"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NICE = {"zone": "Zone", "area_ha": "Area (ha)", "mapped_ha": "Mapped (ha)", "water_ha": "Water (ha)",
        "land_ha": "Land (ha)", "green_cover_pct": "Green cover (%)", "plantable_ha": "Plantable (ha)",
        "seedlings": "Seedlings", "trees": "Trees", "trees_per_ha": "Trees per ha", "flight": "Flight",
        "season": "Season", "green_cover_ha": "Green cover (ha)", "green_cover_pct_of_land": "Green cover (% of land)",
        }
SAT_PAGES = ["Overview", "Vegetation indices", "Change analysis", "Downloads", "Image analysis", "Add a site",
             "About and methods"]
PAGES = ["Overview", "Map", "Vegetation indices", "Change analysis", "Trees and species", "Management zones",
         "Planting planner", "Downloads", "Image analysis", "Add a site", "About and methods"]

st.set_page_config(page_title="GeoForest - restoration monitoring", page_icon="🌱", layout="wide",
                   initial_sidebar_state="auto",
                   menu_items={"Get help": "mailto:patriciashomide6@gmail.com",
                               "Report a bug": "mailto:patriciashomide6@gmail.com",
                               "About": "GeoForest: Geospatial Forest Monitoring. Contact: patriciashomide6@gmail.com"})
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
        t = str(t)
        return t.title() if t.islower() else t   # "baasi" -> "Baasi"; keep names typed with capitals as they are
    p = RESULTS / key / "site.json"
    if p.exists():
        try:
            return _json.loads(p.read_text()).get("title") or key.replace("-", " ").title()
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
        out = render.mask_overlay(_array if _array is not None else _site.water, _site.grid, render.WATER)
    elif kind == "plantable":
        out = render.mask_overlay(_array, _site.grid, render.PLANTABLE)
    elif kind == "paths":
        out = render.mask_overlay(_array, _site.grid, (120, 80, 50, 230))
    elif kind == "plants":
        out = render.classes_overlay(_array, _site.grid, {1: (0, 100, 0, 235), 2: (196, 240, 30, 235)})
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
    if site is None:     # satellite-only site: frame the boundary
        x0, y0, x1, y1 = boundary_gdf.to_crs(4326).total_bounds
        b = gpd.GeoSeries.from_xy([x0, x1], [y0, y1], crs=4326)
    else:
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
                      color="#006400", fill=True, fill_opacity=0.25,
                      tooltip=f"larger tree, confidence {r.score:.2f}, crown {r.crown_w_m:.1f} x {r.crown_h_m:.1f} m").add_to(fg)
    fg.add_to(m)


def add_young(m, young: pd.DataFrame, show=True, limit=15000):
    fg = folium.FeatureGroup(name=f"Young trees and seedlings ({len(young):,})", show=show)
    t = young.nlargest(limit, "crown_area_m2") if len(young) > limit else young
    for r in t.itertuples():
        folium.Circle([r.lat, r.lon], radius=max(0.25, r.crown_diameter_m / 2), weight=1.5, color="#c4f01e",
                      fill=True, fill_opacity=0.3,
                      tooltip=f"young plant, crown about {r.crown_diameter_m:.1f} m across").add_to(fg)
    fg.add_to(m)


def show_map(m, key, height=520, frame: bool = False):
    folium.LayerControl(collapsed=True, position="topright").add_to(m)
    add_frame(m, coordinates=frame)   # north arrow on every map; border with latitude/longitude on NDVI maps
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


def satellite_only(key: str) -> bool:
    """A site with no processed drone flight: monitored by satellite only."""
    return not any((RESULTS / key).glob("*/summary.json"))


def sat_boundary(key: str, boundary_bytes, boundary_name):
    """The boundary of a satellite-only site (or the user's own, uploaded)."""
    if boundary_bytes is None:
        return gpd.read_file(RESULTS / key / "site_boundary.geojson")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / boundary_name
        p.write_bytes(boundary_bytes)
        return load_boundary(p)


def sat_area_ha() -> float:
    from plantmore.s2 import utm_crs

    return float(boundary_gdf.to_crs(utm_crs(boundary_gdf)).area.sum() / 10_000)


def short(month: str) -> str:
    return label(month).split(" (")[0]


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.markdown('<div class="pm-logo">🌱 GeoForest</div><div class="pm-logo-sub">Geospatial Forest Monitoring'
                '</div>', unsafe_allow_html=True)
    sites = sorted(p.name for p in RESULTS.iterdir() if (p / "site_boundary.geojson").exists()) if RESULTS.exists() else []
    if not sites:
        st.error("No processed sites found in results/.")
        st.stop()
    site_key = st.selectbox("Forest Name", sites, index=sites.index(DEFAULT_SITE) if DEFAULT_SITE in sites else 0,
                            format_func=site_title)
    SAT_ONLY = satellite_only(site_key)
    page = st.radio("Menu", SAT_PAGES if SAT_ONLY else PAGES, label_visibility="collapsed")
    with st.expander("Use my own boundary"):
        up = st.file_uploader("Shapefile (.zip), KML/KMZ, GeoJSON or GeoPackage",
                              type=["zip", "kml", "kmz", "geojson", "json", "gpkg"])
        st.caption("All figures are recalculated inside it. Leave empty for the site's own boundary. "
                   "To add a new forest site, use 'Add a site'.")

boundary_bytes, boundary_name = (up.getvalue(), up.name) if up is not None else (None, None)
if SAT_ONLY:
    # a site monitored by satellite only: no drone flights, so no drone grid
    site, flights, flight_a, flight_b, min_score = None, [], None, None, MIN_SCORE
    try:
        boundary_gdf = sat_boundary(site_key, boundary_bytes, boundary_name)
    except Exception as e:
        st.error(f"Could not use that boundary: {e}")
        st.stop()
    if up is not None:
        with st.sidebar:
            st.success("Using your boundary")
    _sat = sorted(p.parent.name for p in (RESULTS / site_key / "satellite").glob("*/s2_ndvi.tif"))
    _span = f"{short(_sat[0])} to {short(_sat[-1])}" if _sat else "maps being made"
    st.markdown(f'<div class="pm-hero"><div><div class="pm-kicker">GeoForest: <span class="pm-kicker-sub">Geospatial Forest Monitoring</span></div>'
                f'<div class="pm-title">{site_title(site_key)}</div>'
                f'<div class="pm-sub">Satellite monitoring (Sentinel-2), one map per dry season</div></div>'
                f'<div class="pm-chips"><span class="pm-chip">{sat_area_ha():.1f} ha</span>'
                f'<span class="pm-chip">{len(_sat)} dry seasons</span>'
                f'<span class="pm-chip">{_span}</span></div></div>', unsafe_allow_html=True)
else:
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
    st.markdown(f'<div class="pm-hero"><div><div class="pm-kicker">GeoForest: <span class="pm-kicker-sub">Geospatial Forest Monitoring</span></div>'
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


def _green_in(df: pd.DataFrame, f: str) -> np.ndarray:
    r, c = S._xy_to_rc(df[["x", "y"]].to_numpy(float), site.grid)
    ok = (r >= 0) & (r < site.grid.shape[0]) & (c >= 0) & (c < site.grid.shape[1])
    out = np.zeros(len(df), bool)
    out[ok] = site.cover[f][r[ok], c[ok]] >= S.GREEN_CELL_PCT
    return out


SAME_PLANT_M = 1.5   # a plant seen in a later flight within 1.5 m of one mapped earlier is the same plant


def plants_current(f):
    """(larger trees, young plants, info) standing in flight f.

    In an open canopy these are the plants detected in f. Once the canopy has closed, crowns touch and most plants
    can no longer be picked out one by one, so the plants mapped in the latest open-canopy flight whose spot is green
    in f are carried forward, plus any plant detected in f that is not one of them. info is None, or
    {"earlier", "carried", "new"}."""
    big, young = plants_for(f)
    if not closed_canopy(f):
        return big, young, None
    earlier, _ = plant_xy_earlier(f)
    if earlier is None:
        return big, young, None
    eb, ey = plants_for(earlier)
    eb = None if eb is None else eb[_green_in(eb, f)].assign(seen=label(earlier))
    ey = None if ey is None else ey[_green_in(ey, f)].assign(seen=label(earlier))
    carried = np.vstack([d[["x", "y"]].to_numpy(float) for d in (eb, ey) if d is not None and len(d)] or
                        [np.zeros((0, 2))])

    def new_only(df):
        """Plants seen in f that are not one carried forward: no earlier plant within the crown (at least 1.5 m)."""
        if df is None or not len(df) or not len(carried):
            return None if df is None else df.assign(seen=label(f))
        from scipy.spatial import cKDTree

        if "crown_w_m" in df:
            r = (df["crown_w_m"] + df["crown_h_m"]).to_numpy(float) / 4
        else:
            r = df["crown_diameter_m"].to_numpy(float) / 2
        r = np.maximum(r, SAME_PLANT_M)
        tree = cKDTree(carried)
        hit = np.array([bool(tree.query_ball_point(p, rr)) for p, rr in zip(df[["x", "y"]].to_numpy(float), r)])
        return df[~hit].assign(seen=label(f))

    nb, ny = new_only(big), new_only(young)
    cat = lambda a, b: pd.concat([d for d in (a, b) if d is not None], ignore_index=True) \
        if (a is not None or b is not None) else None   # noqa: E731
    info = {"earlier": earlier, "carried": len(carried),
            "new": (0 if nb is None else len(nb)) + (0 if ny is None else len(ny))}
    return cat(eb, nb), cat(ey, ny), info


def all_plant_xy(flight):
    big, young, _ = plants_current(flight)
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


@st.cache_data(show_spinner=False, max_entries=4)
def _paths(key: tuple, _site, dry: str, _xy):
    """Paths and tracks: long, narrow open strips in the dry-season flight (left out of plantable ground)."""
    open_ = S.plantable_area(_site.cover[dry], _site.water, _site.inside, _site.grid.res,
                             exclude=S.near_points(_xy, _site.grid, 1.5), drop_paths=False)
    return S.pathways(open_, _site.grid.res)


def add_paths(m):
    p = _paths((site_key, boundary_name, dry_flight, min_score), site, dry_flight, all_plant_xy(dry_flight))
    if p.any():
        add_overlay(m, overlay("paths", (site_key, boundary_name, dry_flight), site, p), "Paths and tracks", show=False)


def plantable_now(open_max=30, buffer_m=15, min_patch=100, plant_gap_m=1.5):
    return _plantable((site_key, boundary_name, dry_flight, open_max, buffer_m, min_patch, plant_gap_m, min_score),
                      site, dry_flight, open_max, buffer_m, min_patch, plant_gap_m, all_plant_xy(dry_flight))


def plantable_overlay(open_max=30, buffer_m=15, plant_gap_m=1.5):
    return overlay("plantable", (site_key, boundary_name, dry_flight, open_max, buffer_m, plant_gap_m, min_score),
                   site, plantable_now(open_max, buffer_m, plant_gap_m=plant_gap_m))


def plants_overlay(flight):
    """Larger trees (dark green) and young plants (lemon green) painted at crown size as one image layer."""
    big, young, _ = plants_current(flight)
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
    if ov is None:
        return
    add_overlay(m, ov, "Trees (dark green) and young plants (lemon green)", show=show)


def latest_wet():
    wet = [f for f in flights if S.season(f) == "wet"]
    return wet[-1] if wet else None


# ------------------------------------------------------------------ extra layers (satellite NDVI, Meta canopy height)

def _read_native(path, band: int = 1):
    """One band of a raster at its own resolution, NaN outside the site boundary, plus its grid."""
    import rasterio
    from rasterio.features import geometry_mask

    with rasterio.open(path) as s:
        if band > s.count:
            a = np.full(s.shape, np.nan, "float32")
        else:
            a = s.read(band).astype("float32")
        if s.nodata is not None and not np.isnan(s.nodata):
            a[a == s.nodata] = np.nan
        g = S.Grid(s.transform, s.shape, str(s.crs), float(s.res[0]))
    out = geometry_mask(list(boundary_gdf.to_crs(g.crs).geometry), out_shape=g.shape, transform=g.transform)
    a[out] = np.nan
    return a, g


WATER_MNDWI = -0.2       # a 10 m pixel is water when its median MNDWI is above -0.2
NDVI_STEP = 0.1          # an NDVI rise or fall of 0.1 or more counts as greener / less green
NDVI_DENSE, NDVI_MODERATE = 0.6, 0.4   # NDVI classes for the land cover chart


def ndvi_path(site_key: str, month: str):
    """The Sentinel-2 NDVI map for a month: beside a drone flight, or a satellite-only month."""
    for p in (RESULTS / site_key / month / "s2_ndvi.tif", RESULTS / site_key / "satellite" / month / "s2_ndvi.tif"):
        if p.exists():
            return p
    return None


def ndvi_months() -> list[str]:
    """Dry-season months with a satellite NDVI map, from the compared flight to the selected one: the drone flight
    months and the satellite-only dry seasons between them (one per year, added automatically)."""
    from plantmore.s2 import dry_season

    lo, hi = sorted([flight_b, flight_a]) if flights else ("0000-00", "9999-99")
    sat = sorted(p.parent.name for p in (RESULTS / site_key / "satellite").glob("*/s2_ndvi.tif"))
    months = sorted({*[f for f in flights if dry_season(f) >= 0], *sat})
    return [m for m in months if lo <= m <= hi and dry_season(m) >= 0 and ndvi_path(site_key, m) is not None]


def middle_month(months: list[str]):
    """The satellite-only month closest to the middle of the period, for the change analysis."""
    sat = [m for m in months if m not in flights]
    if len(months) < 3 or not sat:
        return None
    mid = (pd.Timestamp(months[0] + "-15").value + pd.Timestamp(months[-1] + "-15").value) / 2
    return min(sat, key=lambda m: abs(pd.Timestamp(m + "-15").value - mid))


def mean_ndvi(month: str):
    n = get_ndvi(site_key, month, f"{site_key}-{boundary_name}")
    return None if n is None or not np.isfinite(n[0]).any() else float(np.nanmean(n[0]))


@st.cache_data(show_spinner=False, max_entries=16)
def get_ndvi(site_key: str, flight: str, cache_key: str):
    """(NDVI array, grid, info) for the Sentinel-2 composite around a month, or None."""
    import json as _json

    p = ndvi_path(site_key, flight)
    if p is None:
        return None
    a, g = _read_native(p)
    w, _ = _read_native(p, band=4)          # median MNDWI of the clear looks (Sentinel-2)
    water = np.isfinite(w) & (w > WATER_MNDWI)
    a[water] = np.nan
    info = _json.loads((p.with_suffix(".json")).read_text()) if p.with_suffix(".json").exists() else {}
    info["water_ha"] = None if not np.isfinite(w).any() else round(float(water.sum() * g.res ** 2 / 10_000), 2)
    return a, g, info, water


def sat_water_ha(month: str):
    n = get_ndvi(site_key, month, f"{site_key}-{boundary_name}")
    return None if n is None else n[2].get("water_ha")


def ndvi_overlay(key: tuple, _arr, _grid, change: bool = False):
    if change:
        return render.ramp_overlay(_arr, _grid, render.CHANGE_RAMP, -0.3, 0.3)
    return render.ramp_overlay(_arr, _grid, render.NDVI_RAMP, 0.0, 0.9)

WATER_RGBA = (52, 120, 200, 235)


def _inside_native(g):
    """0 inside the site boundary, NaN outside, on a native satellite grid."""
    from rasterio.features import geometry_mask

    out = geometry_mask(list(boundary_gdf.to_crs(g.crs).geometry), out_shape=g.shape, transform=g.transform)
    return np.where(out, np.nan, 0.0)


def add_sat_water(m, water, grid, name="Water (satellite)"):
    """Open water in blue, so the places left out of NDVI do not show as gaps."""
    if water is not None and water.any():
        add_overlay(m, render.classes_overlay(water.astype("uint8"), grid, {1: WATER_RGBA}), name, opacity=0.9)


def legend_bar(ramp, left: str, right: str, title: str):
    st.markdown(f'<div class="pm-legend"><div class="pm-legend-title">{title}</div>'
                f'<div class="pm-legend-bar" style="background:{render.ramp_css(ramp)}"></div>'
                f'<div class="pm-legend-ends"><span>{left}</span><span>{right}</span></div></div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------ trees from the drone height model, species

def elevation_month():
    el = site_setting(site_key, "elevation") or {}
    return str(el.get("date"))[:7] if el.get("date") else None


@st.cache_data(show_spinner=False)
def get_tree_tops(site_key: str, cache_key: str):
    """Tree tops from the drone height model, with `older` = the 2020 canopy there was already 5 m or taller."""
    import json as _json

    d = RESULTS / site_key / "elevation"
    if not (d / "tree_tops.csv").exists():
        return None
    tops = pd.read_csv(d / "tree_tops.csv")
    r, c = S._xy_to_rc(tops[["x", "y"]].to_numpy(float), site.grid)
    ok = (r >= 0) & (r < site.grid.shape[0]) & (c >= 0) & (c < site.grid.shape[1])
    inside = np.zeros(len(tops), bool)
    inside[ok] = site.inside[r[ok], c[ok]] & ~site.water[r[ok], c[ok]]
    tops = tops[inside].reset_index(drop=True)
    tops["older"] = False
    meta = RESULTS / site_key / "meta_chm.tif"
    if meta.exists():
        from scipy import ndimage as ndi

        a, g = _read_native(meta)
        mx = ndi.maximum_filter(np.nan_to_num(a, nan=-1), size=7)      # tallest 2020 value within 3 m
        r, c = S._xy_to_rc(tops[["x", "y"]].to_numpy(float), g)
        ok = (r >= 0) & (r < g.shape[0]) & (c >= 0) & (c < g.shape[1])
        v = np.full(len(tops), -1.0)
        v[ok] = mx[r[ok], c[ok]]
        tops["older"] = v >= 5
    info = _json.loads((d / "canopy_info.json").read_text()) if (d / "canopy_info.json").exists() else {}
    return tops, info


def inventory_table():
    p = ROOT / "sites" / site_key / "inventory_summary.csv"
    return pd.read_csv(p) if p.exists() else None


def page_trees():
    st.subheader("Trees and species")
    f = elevation_month()
    t = get_tree_tops(site_key, f"{site_key}-{boundary_name}") if f else None
    if t is None:
        st.info("Tree heights need the drone survey's elevation model (DEM). Add it to the site's Drive folder and "
                "name it under elevation: in site.yaml.")
        return
    tops, info = t
    new, old = tops[~tops["older"]], tops[tops["older"]]
    land_ha = S.site_summary(site, f)["land_ha"]
    c = st.columns(4)
    c[0].metric("Tree crowns 2 m+", f"{len(tops):,}",
                help="Tree tops at least 2 m tall in the drone height model.")
    c[1].metric("New since 2020", f"{len(new):,}", help="Mostly the rehabilitation planting.")
    c[2].metric("Median height (new)", f"{new['height_m'].median():.1f} m" if len(new) else "-",
                help="Of the crowns new since 2020.")
    c[3].metric("Tallest", f"{tops['height_m'].max():.0f} m")
    fig = go.Figure()
    bins = dict(start=2, end=30, size=1)
    fig.add_trace(go.Histogram(x=new["height_m"], name="New since 2020", xbins=bins, marker_color="#1f9fb4"))
    fig.add_trace(go.Histogram(x=old["height_m"], name="Older", xbins=bins, marker_color="#f08c00"))
    fig.update_layout(barmode="stack", height=300, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"Tree heights, {short(f)} (drone height model)", xaxis_title="height (m)",
                      yaxis_title="crowns", legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, use_container_width=True)

    inv = inventory_table()
    if inv is not None:
        st.markdown("**Species (field inventory sample)**")
        n_new = len(new)
        tab = pd.DataFrame({
            "Species": inv["species"],
            "Sample share (%)": inv["share_pct"],
            "Trees sampled": inv["trees_sampled"],
            "Height (m)": inv["height_mean_m"],
            "Tallest (m)": inv["height_max_m"],
            "Stem diameter (cm)": inv["dbh_mean_cm"],
            "Crown width (m)": inv["crown_mean_m"],
            "Estimated crowns": (inv["share_pct"] / 100 * n_new).round().astype(int),
        })
        num = st.column_config.NumberColumn
        st.dataframe(tab, hide_index=True, use_container_width=True, column_config={
            "Species": st.column_config.TextColumn(width="medium"),
            "Sample share (%)": num(format="%.1f"), "Trees sampled": num(format="%d"),
            "Height (m)": num(format="%.1f"), "Tallest (m)": num(format="%.1f"),
            "Stem diameter (cm)": num(format="%.1f"), "Crown width (m)": num(format="%.1f"),
            "Estimated crowns": num(format="%d")})
        st.caption("Field inventory sample; mean values. See About and methods for how this table is made.")


# ------------------------------------------------------------------ pages

CLOSED_CANOPY_PCT = 80   # above this share of green land, crowns touch and plants cannot be counted one by one


def closed_canopy(f) -> bool:
    return (S.site_summary(site, f)["green_cover_pct_of_land"] or 0) >= CLOSED_CANOPY_PCT


def plant_xy_earlier(f):
    """The latest earlier flight with plant counts in an open canopy, and its plant positions."""
    for e in sorted([x for x in flights if x < f and S.season(x) == S.season(f)], reverse=True):
        b, y = plants_for(e)
        xy = np.vstack([d[["x", "y"]].to_numpy(float) for d in (b, y) if d is not None and len(d)] or
                       [np.zeros((0, 2))])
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
    big, young, info = plants_current(f)
    n_big = None if big is None else len(big)
    n_young = None if young is None else len(young)
    total = None if n_big is None and n_young is None else (n_big or 0) + (n_young or 0)
    if info:
        col.metric("Trees and young plants", f"{total:,}",
                   f"{info['carried']:,} from {short(info['earlier'])} + {info['new']:,} also seen in {short(f)}",
                   delta_color="off",
                   help=f"The canopy has closed in {label(f)}, so crowns touch and most plants cannot be picked out "
                        f"one by one. The count is the {info['carried']:,} trees and young plants mapped in "
                        f"{label(info['earlier'])} whose spot is still green, plus {info['new']:,} trees and plants picked "
                        f"out in {label(f)} that were not mapped in {short(info['earlier'])} (mostly trees in groups "
                        f"that could not be separated then).")
        return
    col.metric("Trees and young plants", "pending" if total is None else f"{total:,}",
               help=f"From the {label(f)} flight: {n_big or 0:,} larger trees + {n_young or 0:,} young "
                    "trees and seedlings. Uncalibrated estimate. Every plant, with latitude and longitude, is in Downloads.")


def card_flight() -> str:
    """The flight the cards describe: the one shown in the map view, else the selected flight."""
    view = st.session_state.get(f"view-{page}")
    for f in (flight_a, flight_b):
        if view == label(f):
            return f
    return flight_a


def kpis(f=None):
    f = f or flight_a
    other = flight_b if f == flight_a else flight_a
    dry, _ = S.pick_dry_flight([x for x in flights if x <= f] or flights)
    plant = _plantable((site_key, boundary_name, dry, 30, 15, 100, 1.5, min_score),
                       site, dry, 30, 15, 100, 1.5, all_plant_xy(dry))
    plant_ha = float(plant.sum() * site.grid.cell_ha)
    seedlings = planner.seedlings_needed(plant_ha, 3.0, "square", 0.15)["total"]
    if f != flight_a:
        st.markdown(f'<p class="pm-note">Figures below are for <b>{label(f)}</b>, the flight shown in the map.</p>',
                    unsafe_allow_html=True)
    c = st.columns(5)
    plant_card(c[0], dry)
    gc, gc_o = (S.site_summary(site, x)["green_cover_pct_of_land"] for x in (f, other))
    c[4].metric("Green cover", "-" if gc is None else f"{gc:.0f}%",
                f"{gc - gc_o:+.0f} points since {short(other)}" if other < f and gc is not None and gc_o is not None
                else None,
                help=f"Share of the site's land that is green in the {short(f)} drone image (trees, shrubs and grass).")
    nd, nd_o = mean_ndvi(f), mean_ndvi(other)
    c[1].metric("Satellite NDVI", "-" if nd is None else f"{nd:.2f}",
                f"{nd - nd_o:+.2f} since {short(other)}" if other < f and nd is not None and nd_o is not None else None,
                help=f"Average NDVI of the site's land, {short(f)}, from Sentinel-2 satellite images. "
                     "0 = bare ground, about 0.8 = dense green leaves.")
    c[2].metric("Plantable area", f"{plant_ha:.1f} ha",
                help=f"Open ground in the {label(dry)} flight, away from water and at least 1.5 m from any "
                     "detected tree or seedling.")
    c[3].metric("Seedlings needed", f"{seedlings:,}", help="To fill the plantable area at 3 x 3 m spacing, plus "
                "15% to replace seedlings that die. Change this in the Planting planner.")


def compare_slider(fa, fb, height=560):
    """Two drone images stacked; drag the handle to slide between them."""
    a_url, _ = get_rgb_overlay(site_key, fa, site, f"{site_key}-{fa}-{boundary_name}")
    b_url, _ = get_rgb_overlay(site_key, fb, site, f"{site_key}-{fb}-{boundary_name}")
    compare_images(a_url, b_url, label(fa).split(" (")[0], label(fb).split(" (")[0], height,
                   f"Left: {label(fb)}. Right: {label(fa)}. Drag the handle (or tap anywhere on the image) to slide "
                   "between the two flights.")


def compare_images(a_url, b_url, la, lb, height=560, note=""):
    """Image b on the left, image a on the right; drag the handle to slide between them."""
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
    if note:
        st.markdown(f'<p class="pm-note">{note}</p>', unsafe_allow_html=True)


def map_tabs():
    if flight_a != flight_b:
        views = ["Slide to compare", label(flight_a), label(flight_b)]
    else:
        views = [label(flight_a)]
    view = st.segmented_control("Map view", views, default=views[0], key=f"view-{page}",
                                label_visibility="collapsed") or views[0]
    if view == "Slide to compare":
        compare_slider(flight_a, flight_b)
        return
    f = flight_a if view == label(flight_a) else flight_b
    m = base_map(site)
    add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), "Drone image")
    n = get_ndvi(site_key, f, f"{site_key}-{boundary_name}")
    if n is not None:
        add_overlay(m, ndvi_overlay(("ndvi", f, site_key, boundary_name), n[0], n[1]), f"Satellite NDVI {short(f)}",
                    show=False, opacity=0.8)
    add_overlay(m, overlay("water", (site_key, boundary_name, f), site, site.water_by_flight[f] & site.inside),
                f"Water {short(f)}", show=False)
    add_plants(m, f)
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"map-{view}-{page}")
    st.markdown('<p class="pm-note">Tap the layers icon (top right of the map) to switch layers.</p>',
                unsafe_allow_html=True)


def growth_chart():
    dry_season_chart(ndvi_months(), title="Dry-season NDVI by year (satellite)")


def cover_donut(f=None):
    f = f or flight_a
    n = get_ndvi(site_key, f, f"{site_key}-{boundary_name}")
    if n is None:
        return
    a = n[0][np.isfinite(n[0])]
    px_ha = n[1].res ** 2 / 10_000
    water = float(sat_water_ha(f) or 0.0)
    df = pd.DataFrame({"class": [f"Dense ({NDVI_DENSE}+)", f"Moderate ({NDVI_MODERATE}-{NDVI_DENSE})",
                                 f"Sparse/bare (<{NDVI_MODERATE})", "Water"],
                       "ha": [float((a >= NDVI_DENSE).sum() * px_ha),
                              float(((a >= NDVI_MODERATE) & (a < NDVI_DENSE)).sum() * px_ha),
                              float((a < NDVI_MODERATE).sum() * px_ha), water]})
    colours = ["#1f6b45", "#7cc36a", "#d9c58f", "#1e78e6"]
    fig = px.pie(df, names="class", values="ha", hole=0.55, title=f"Land cover, {short(f)} (satellite NDVI)",
                 color="class", color_discrete_map=dict(zip(df["class"], colours)))
    fig.update_traces(textinfo="percent", textposition="inside", hovertemplate="%{label}: %{value:.1f} ha<extra></extra>",
                      sort=False)
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10), title_x=0,
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.02, yanchor="top", font=dict(size=14)))
    st.plotly_chart(fig, use_container_width=True)


def page_overview():
    f = card_flight()
    kpis(f)
    map_tabs()
    a, b = st.columns(2)
    with a:
        growth_chart()
    with b:
        cover_donut(f)


def page_map():
    choices = [flight_a, flight_b] if flight_b != flight_a else [flight_a]
    pick = st.segmented_control("Flight", [label(f) for f in choices], default=label(choices[0]), key="map-flight",
                                label_visibility="collapsed") or label(choices[0])
    f = choices[[label(x) for x in choices].index(pick)]
    dry, _ = S.pick_dry_flight([x for x in flights if x <= f] or flights)
    plant = _plantable((site_key, boundary_name, dry, 30, 15, 100, 1.5, min_score),
                       site, dry, 30, 15, 100, 1.5, all_plant_xy(dry))
    m = base_map(site, 640)
    add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), f"Drone image {short(f)}")
    n = get_ndvi(site_key, f, f"{site_key}-{boundary_name}")
    if n is not None:
        add_overlay(m, ndvi_overlay(("ndvi", f, site_key, boundary_name), n[0], n[1]), f"Satellite NDVI {short(f)}",
                    show=False, opacity=0.8)
    add_overlay(m, overlay("water", (site_key, boundary_name, f), site, site.water_by_flight[f] & site.inside),
                f"Water {short(f)}", show=False)
    add_overlay(m, overlay("plantable", (site_key, boundary_name, dry, 30, 15, 1.5, min_score), site, plant),
                f"Plantable ground {short(dry)}", show=False)
    add_paths(m)
    add_plants(m, f)
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"map-full-{f}", height=640)
    st.caption("Use the layer list (top right) to switch layers on and off.")


WATER_CLASS = 6    # display only: open water on the change maps
CHANGE_CLASSES = [(S.BECAME_VEG, "New vegetation", (40, 170, 60, 230)),
                  (S.DENSER, "Denser vegetation", (160, 220, 90, 230)),
                  (S.LOST_VEG, "Lost vegetation", (220, 50, 40, 230)),
                  (S.THINNER, "Thinner vegetation", (240, 150, 50, 230))]
OTHER_CLASSES = [(S.STABLE_VEG, "Vegetation in both years", (95, 125, 85, 230)),
                 (S.NO_VEG, "No vegetation in either year", (225, 205, 160, 230)),
                 (WATER_CLASS, "Water", (52, 120, 200, 235))]
ALL_CLASSES = CHANGE_CLASSES + OTHER_CLASSES


def class_legend(present):
    """Chips for every class shown on the map, in a fixed order."""
    st.markdown("".join(f'<span class="pm-chip-dark" style="background:rgba{col[:3] + (0.95,)};'
                        f'{"color:#222;" if k == S.NO_VEG else ""}">{name}</span>'
                        for k, name, col in ALL_CLASSES if k in present), unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=8)
def drone_change(key: tuple, _site, fa: str, fb: str):
    lo, hi = sorted([fa, fb])
    land = _site.inside & ~_site.water
    return S.site_change(_site, lo, hi, land)


@st.cache_data(show_spinner=False, max_entries=8)
def drone_change_overlay(key: tuple, _site, _cls):
    return render.classes_overlay(_cls, _site.grid, {k: c for k, _, c in ALL_CLASSES})


def drone_change_display(cls):
    """Every cell inside the site gets a colour: the change classes, unchanged classes and water."""
    d = np.array(cls, copy=True)
    d[site.inside & site.water] = WATER_CLASS
    return render.fill_classes(d, site.inside, S.NODATA)


def drone_change_block(key: str, height: int = 520):
    """Vegetation change between the two drone flights (0.5 m cells, green share averaged over about 5 m)."""
    lo, hi = sorted([flight_a, flight_b])
    if lo == hi:
        st.info("Choose two different flights in the sidebar to see the change.")
        return
    cls = drone_change((site_key, boundary_name, lo, hi), site, lo, hi)
    rf_both = lo in site.rf and hi in site.rf
    shown_cls = [x for x in CHANGE_CLASSES if not (rf_both and x[0] in (S.DENSER, S.THINNER))]
    c = st.columns(len(shown_cls))
    for col, (k, name, _) in zip(c, shown_cls):
        col.metric(name, f"{(cls == k).sum() * site.grid.cell_ha:.1f} ha")
    m = base_map(site, height)
    shown = drone_change_display(cls)
    add_overlay(m, drone_change_overlay((site_key, boundary_name, lo, hi, "all"), site, shown),
                f"Vegetation change {short(lo)} to {short(hi)}", opacity=0.9)
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"chg-{key}-{lo}-{hi}", height=height)
    class_legend(set(np.unique(shown)))
    if rf_both:
        st.caption(f"From the drone images of {label(lo)} and {label(hi)}, classified with Random Forest.")
    else:
        st.caption(f"From the drone images of {label(lo)} and {label(hi)}. A place counts as vegetated when at least "
                   f"half of it is green, averaged over about 5 m; denser or thinner means vegetated in both years "
                   f"with the green share up or down by {S.DENSER_STEP_PCT} points or more.")


DEFAULT_VEG_NDVI = 0.57   # matched to the drone's vegetated area at Awba Dam (two flights); used where no match exists


@st.cache_data(show_spinner=False, max_entries=4)
def veg_ndvi_threshold(site_key: str, cache_key: str) -> float:
    """NDVI above which a 10 m pixel counts as vegetated: the value that best reproduces the drone's vegetated area
    at the drone flights (DEFAULT_VEG_NDVI where there are no two drone flights to match)."""
    land = site.inside & ~site.water
    pairs = []
    for f in flights:
        nd = ndvi_on_grid(site_key, f, cache_key)
        if nd is not None:
            pairs.append((nd, S.vegetation_mask(site, f, land)))
    if len(pairs) < 2:
        return DEFAULT_VEG_NDVI
    best, best_err = DEFAULT_VEG_NDVI, None
    for t in np.arange(0.30, 0.80, 0.01):
        err = sum((float((np.isfinite(nd) & land & (nd >= t)).sum()) - float((v & land).sum())) ** 2 for nd, v in pairs)
        if best_err is None or err < best_err:
            best, best_err = round(float(t), 2), err
    return best


def ndvi_change_view(a: str, b: str, key: str, height: int = 460):
    """NDVI change between two dry seasons (satellite, 10 m): metrics, map and legend."""
    na, nb = (get_ndvi(site_key, x, f"{site_key}-{boundary_name}") for x in (a, b))
    if na is None or nb is None:
        st.info("Satellite map not available for one of these dates.")
        return
    d = nb[0] - na[0]
    codes = ndvi_change_codes(d)
    shown = render.fill_gaps(d, ~(na[3] | nb[3]) & ~np.isnan(_inside_native(nb[1])))
    px_ha = nb[1].res ** 2 / 10_000
    c = st.columns(3)
    c[0].metric("Greener", f"{(codes == 1).sum() * px_ha:.1f} ha", help=f"NDVI rose by {NDVI_STEP} or more.")
    c[1].metric("Less green", f"{(codes == 2).sum() * px_ha:.1f} ha", help=f"NDVI fell by {NDVI_STEP} or more.")
    c[2].metric("About the same", f"{(codes == 0).sum() * px_ha:.1f} ha")
    m = base_map(site, height)
    add_overlay(m, ndvi_overlay(("chg", a, b, site_key, boundary_name), shown, nb[1], True),
                f"NDVI change, {short(a)} to {short(b)}", opacity=0.85)
    add_sat_water(m, na[3] | nb[3], nb[1])
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"ndvi-chg-{key}-{a}-{b}", height=height)
    legend_bar(render.CHANGE_RAMP, "-0.3 (less green)", "+0.3 (greener)", "NDVI change")
    class_legend({WATER_CLASS})
    st.caption("Sentinel-2, 10 m pixels, dry season each year.")


def sat_veg_change_view(a: str, b: str, t: float, key: str, height: int = 460):
    """Vegetated / not vegetated change between two dry seasons from satellite NDVI (threshold t)."""
    na, nb = (get_ndvi(site_key, x, f"{site_key}-{boundary_name}") for x in (a, b))
    if na is None or nb is None:
        st.info("Satellite map not available for one of these dates.")
        return
    A, B, g = na[0], nb[0], nb[1]
    va, vb = np.isfinite(A) & (A >= t), np.isfinite(B) & (B >= t)
    ok = np.isfinite(A) & np.isfinite(B)
    cls = np.full(A.shape, S.NODATA, "uint8")
    cls[ok] = S.NO_VEG
    cls[ok & ~va & vb] = S.BECAME_VEG
    cls[ok & va & ~vb] = S.LOST_VEG
    cls[ok & va & vb] = S.STABLE_VEG
    px = g.res ** 2 / 10_000
    cc = st.columns(2)
    cc[0].metric("New vegetation", f"{(cls == S.BECAME_VEG).sum() * px:.1f} ha")
    cc[1].metric("Lost vegetation", f"{(cls == S.LOST_VEG).sum() * px:.1f} ha")
    inside = ~np.isnan(_inside_native(g))
    shown = cls.copy()
    shown[(na[3] | nb[3]) & inside] = WATER_CLASS
    shown = render.fill_classes(shown, inside, S.NODATA, max_px=3)
    m = base_map(site, height)
    add_overlay(m, render.classes_overlay(shown, g, {k: col for k, _, col in ALL_CLASSES}),
                f"Vegetation change {short(a)} to {short(b)} (satellite)", opacity=0.9)
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"satchg-{key}-{a}-{b}", height=height)
    class_legend(set(np.unique(shown)))
    st.caption(f"Sentinel-2, 10 m pixels: vegetated where NDVI is {t:.2f} or more.")


def ndvi_pairs(months):
    pairs = [(months[i], months[i + 1]) for i in range(len(months) - 1)]
    return ([(months[0], months[-1])] if len(months) > 2 else []) + pairs


def vegetated_chart(df: pd.DataFrame, height: int = 280):
    colours = {"Drone": "#2e8b57", "Satellite": "#7fb3d5"}
    fig = go.Figure()
    for src in df["Source"].unique():
        d = df[df["Source"] == src]
        fig.add_bar(x=d["Year"], y=d["Vegetation (ha)"], name=src, marker_color=colours.get(src, "#888"),
                    text=[f"{v:.1f}" for v in d["Vegetation (ha)"]], textposition="outside")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), title="Vegetation area by dry season",
                      yaxis_title="ha", xaxis=dict(categoryorder="array", categoryarray=list(df["Year"])),
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    st.plotly_chart(fig, use_container_width=True)


CHANGE_COL = "Change in vegetation area since previous row (ha)"


def change_table(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df[CHANGE_COL] = df["Vegetation (ha)"].diff().round(1)
    return df


def change_metrics(df: pd.DataFrame, help_for):
    c = st.columns(len(df))
    for col, (_, r) in zip(c, df.iterrows()):
        ch = r[CHANGE_COL]
        col.metric(f"Vegetation {r['Year']}", f"{r['Vegetation (ha)']:.1f} ha", None if pd.isna(ch) else f"{ch:+.1f} ha",
                   help=help_for(r))


def show_change_table(df: pd.DataFrame):
    show = df.copy()
    show[CHANGE_COL] = [("-" if pd.isna(v) else f"{v:+.1f}") for v in df[CHANGE_COL]]
    st.dataframe(show, hide_index=True, use_container_width=True)


def page_change():
    st.subheader("Change analysis")
    months = ndvi_months()
    mid = middle_month(months)
    lo, hi = sorted([flight_a, flight_b])
    land = site.inside & ~site.water
    land_ha = float(land.sum() * site.grid.cell_ha)
    t = veg_ndvi_threshold(site_key, f"{site_key}-{boundary_name}")
    rows = []
    for mo in sorted({lo, hi} | ({mid} if mid else set())):
        if mo in site.cover:
            veg = float(S.vegetation_mask(site, mo, land).sum() * site.grid.cell_ha)
            src = "Drone"
        else:
            nd = ndvi_on_grid(site_key, mo, f"{site_key}-{boundary_name}")
            veg = float((np.isfinite(nd) & land & (nd >= t)).sum() * site.grid.cell_ha) if nd is not None else np.nan
            src = "Satellite"
        rows.append({"Year": short(mo), "Source": src, "Vegetation (ha)": round(veg, 1),
                     "Vegetation (% of land)": round(100 * veg / land_ha, 1) if land_ha else None,
                     "Water (ha, satellite)": sat_water_ha(mo)})
    df = change_table(rows)
    change_metrics(df, lambda r: (("Drone image, Random Forest classification." if site.rf else
                                   "Drone image: at least half of the ground green, averaged over about 5 m.")
                                  if r["Source"] == "Drone" else
                                  f"Satellite: NDVI of {t:.2f} or more, the level that matches the drone's "
                                  "vegetated area on the flight dates."))
    # every change map in one place
    views = {}
    if lo != hi:
        views[f"Vegetation {short(lo)} to {short(hi)} (drone)"] = ("drone", lo, hi)
    if mid:
        views[f"Vegetation {short(lo)} to {short(mid)} (satellite)"] = ("sat", lo, mid)
        views[f"Vegetation {short(mid)} to {short(hi)} (satellite)"] = ("sat", mid, hi)
    for a, b in ndvi_pairs(months):
        views[f"NDVI {short(a)} to {short(b)}"] = ("ndvi", a, b)
    if lo == hi:
        st.info("Choose two different flights in the sidebar (Flight and Compare with) to see the change.")
    if views:
        names = list(views)
        view = st.segmented_control("Change map", names, default=names[0], key="change-view",
                                    label_visibility="collapsed") or names[0]
        kind, a, b = views[view]
        if kind == "drone":
            drone_change_block("change")
        elif kind == "sat":
            sat_veg_change_view(a, b, t, "change")
        else:
            ndvi_change_view(a, b, "change")
    vegetated_chart(df)
    show_change_table(df)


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
    tab = with_zone_ndvi(tab, zones, zid, flight_a)
    m = base_map(site, 480)
    add_overlay(m, get_rgb_overlay(site_key, flight_a, site, f"{site_key}-{flight_a}-{boundary_name}"), "Drone image")
    add_overlay(m, plantable_overlay(), "Plantable ground", show=False)
    add_paths(m)
    add_boundary(m, boundary_gdf, zones=zones)
    show_map(m, key="zones-map", height=480)
    st.dataframe(tab.rename(columns=NICE), hide_index=True, use_container_width=True)
    st.caption(f"Mean NDVI from the satellite map of {label(flight_a)}; plantable ground, trees and young plants from "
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
    add_paths(m)
    add_plants(m, dry_flight)
    add_boundary(m, boundary_gdf, zones=zones)
    show_map(m, key="planner-map", height=460)
    st.dataframe(tab, hide_index=True, use_container_width=True)
    st.download_button("Download planting plan (CSV)", tab.assign(Species=species, **{"Spacing (m)": spacing}, Layout=layout)
                       .to_csv(index=False), f"planting_plan_{site_key}.csv", "text/csv")
    st.caption(f"Yellow on the map = plantable ground. Blocks are temporary {BLOCK_M} m squares, not the "
               "department's zones. Roads, paths and very small seedlings the detector missed are not removed: "
               "check on the map before ordering seedlings.")


def dry_season_chart(months, height=300, title="Dry-season NDVI, year by year (satellite)"):
    vals = [(short(m), mean_ndvi(m)) for m in months]
    vals = [(k, v) for k, v in vals if v is not None]
    if not vals:
        return
    fig = go.Figure(go.Bar(x=[k for k, _ in vals], y=[v for _, v in vals], text=[f"{v:.2f}" for _, v in vals],
                           textposition="outside", marker_color="#2e8b57"))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), title=title, yaxis_title="Mean NDVI",
                      yaxis_range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)


def page_indices():
    st.subheader("Vegetation indices (satellite)")
    months = ndvi_months()
    if not months:
        st.info("The satellite maps have not been made yet. They are made automatically with the weekly satellite "
                "update.")
        return
    st.markdown('<p class="pm-note">Sentinel-2 NDVI for each dry season (one map per year, added automatically). '
                'NDVI runs from about 0 for bare ground to about 0.8 for dense green leaves.</p>',
                unsafe_allow_html=True)
    dry_season_chart(months)
    st.markdown("**NDVI maps**")
    ndvi_explorer("indices")
    rows = []
    for mo in months:
        n = get_ndvi(site_key, mo, f"{site_key}-{boundary_name}")
        a = n[0][np.isfinite(n[0])]
        px_ha = n[1].res ** 2 / 10_000
        rows.append({"Dry season": short(mo), "Mean NDVI": round(float(a.mean()), 2) if a.size else None,
                     f"Dense, NDVI {NDVI_DENSE}+ (ha)": round(float((a >= NDVI_DENSE).sum() * px_ha), 1),
                     f"Moderate, {NDVI_MODERATE}-{NDVI_DENSE} (ha)":
                         round(float(((a >= NDVI_MODERATE) & (a < NDVI_DENSE)).sum() * px_ha), 1),
                     f"Sparse or bare, under {NDVI_MODERATE} (ha)": round(float((a < NDVI_MODERATE).sum() * px_ha), 1),
                     "Water (ha)": n[2].get("water_ha")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def ndvi_change_codes(d: np.ndarray) -> np.ndarray:
    """1 greener, 2 less green, 0 about the same, 255 no data, from an NDVI difference."""
    out = np.full(d.shape, 255, "uint8")
    ok = np.isfinite(d)
    out[ok] = 0
    out[ok & (d >= NDVI_STEP)] = 1
    out[ok & (d <= -NDVI_STEP)] = 2
    return out


def ndvi_explorer(key: str):
    """Satellite NDVI map for every dry season (drone flight months and satellite-only years). Changes between
    them are on the Change analysis page."""
    months = ndvi_months()
    if not months:
        st.info("The satellite NDVI maps have not been made yet. They are made automatically with the weekly "
                "satellite update.")
        return
    maps = {m: get_ndvi(site_key, m, f"{site_key}-{boundary_name}") for m in months}
    cols = st.columns(len(months))
    prev = None
    for col, m in zip(cols, months):
        v = mean_ndvi(m)
        col.metric(f"NDVI {short(m)}", "-" if v is None else f"{v:.2f}",
                   None if prev is None or v is None else f"{v - prev:+.2f} since {short(months[months.index(m) - 1])}",
                   help=f"Average NDVI of the site's land, {short(m)} dry season. "
                        "0 = bare ground, about 0.8 = dense green leaves.")
        prev = v
    views = [f"NDVI {short(m)}" for m in months]
    view = st.segmented_control("NDVI view", views, default=views[-1], key=f"ndvi-view-{key}",
                                label_visibility="collapsed") or views[-1]
    mo = months[views.index(view)]
    m = base_map(site)
    shown = render.fill_gaps(maps[mo][0], ~maps[mo][3] & ~np.isnan(_inside_native(maps[mo][1])))
    add_overlay(m, ndvi_overlay(("ndvi", mo, site_key, boundary_name), shown, maps[mo][1]),
                f"Satellite NDVI {short(mo)}", opacity=0.85)
    add_sat_water(m, maps[mo][3], maps[mo][1])
    add_boundary(m, boundary_gdf)
    show_map(m, key=f"ndvi-map-{key}-{view}", height=460, frame=True)
    legend_bar(render.NDVI_RAMP, "0 (bare / dry)", "0.9 (dense green leaf)", "NDVI")
    st.markdown(f'<span class="pm-chip-dark" style="background:rgba{WATER_RGBA[:3] + (0.9,)}">Water</span>',
                unsafe_allow_html=True)
    st.caption("Sentinel-2, 10 m pixels (each square is 10 x 10 m: patches, not single trees); water removed. "
               "All maps are from the dry season.")


def plants_table(flight) -> pd.DataFrame:
    big, young, _ = plants_current(flight)
    parts = []
    if big is not None and len(big):
        parts.append(pd.DataFrame({"Type": "Larger tree", "Mapped in": big.get("seen", label(flight)),
                                   "Latitude": big["lat"], "Longitude": big["lon"],
                                   "Crown across, east-west (m)": big["crown_w_m"],
                                   "Crown across, north-south (m)": big["crown_h_m"], "Confidence": big["score"]}))
    if young is not None and len(young):
        parts.append(pd.DataFrame({"Type": "Young tree or seedling", "Mapped in": young.get("seen", label(flight)),
                                   "Latitude": young["lat"], "Longitude": young["lon"],
                                   "Crown across, east-west (m)": young["crown_diameter_m"],
                                   "Crown across, north-south (m)": young["crown_diameter_m"], "Confidence": np.nan}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["Type", "Mapped in", "Latitude", "Longitude", "Crown across, east-west (m)", "Crown across, north-south (m)", "Confidence"])


@st.cache_data(show_spinner=False, max_entries=8)
def ndvi_on_grid(site_key: str, month: str, cache_key: str):
    p = ndvi_path(site_key, month)
    if p is None:
        return None
    a = S.read_on_grid(p, site.grid, resampling="nearest")
    w = S.read_on_grid(p, site.grid, bands=4, resampling="nearest") if _band_count(p) >= 4 else np.full_like(a, -1)
    a[~site.inside | (w > WATER_MNDWI)] = np.nan
    return a


@st.cache_data(show_spinner=False, max_entries=8)
def sat_water_on_grid(site_key: str, month: str, cache_key: str):
    p = ndvi_path(site_key, month)
    if p is None or _band_count(p) < 4:
        return None
    w = S.read_on_grid(p, site.grid, bands=4, resampling="nearest")
    return (w > WATER_MNDWI) & site.inside


def _band_count(p) -> int:
    import rasterio

    with rasterio.open(p) as src:
        return src.count


def with_zone_ndvi(tab: pd.DataFrame, zones, zid: np.ndarray, month: str) -> pd.DataFrame:
    """Replace the drone green cover column with the zone's mean satellite NDVI."""
    tab = tab.drop(columns=["green_cover_pct"], errors="ignore")
    w = sat_water_on_grid(site_key, month, f"{site_key}-{boundary_name}")
    if w is not None:
        wha = np.bincount(zid[w & (zid > 0)], minlength=len(zones) + 1)[1:] * site.grid.cell_ha
        by_zone_w = dict(zip(zones["zone"].values, wha))
        tab["water_ha"] = tab["zone"].map(by_zone_w).round(2)
        tab["land_ha"] = (tab["area_ha"] - tab["water_ha"]).clip(lower=0).round(2)
    nd = ndvi_on_grid(site_key, month, f"{site_key}-{boundary_name}")
    if nd is None:
        return tab
    ok = np.isfinite(nd) & (zid > 0)
    n = len(zones)
    sums = np.bincount(zid[ok], weights=nd[ok], minlength=n + 1)[1:]
    cnt = np.bincount(zid[ok], minlength=n + 1)[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(cnt > 0, sums / cnt, np.nan)
    by_zone = dict(zip(zones["zone"].values, means))
    tab.insert(min(5, len(tab.columns)), f"Mean NDVI {short(month)}", tab["zone"].map(by_zone).round(2))
    return tab


def zones_now() -> pd.DataFrame:
    zones = S.grid_zones(boundary_gdf, size_m=BLOCK_M)
    zid = S.zone_raster(zones, site.grid)
    txy = all_plant_xy(dry_flight)
    tab = S.zone_table(zones, zid, site.grid, site.cover[flight_a], site.water, plantable_now(),
                       planner.seedlings_per_ha(3.0), REPLACEMENTS, trees_xy=txy if len(txy) else None)
    return with_zone_ndvi(tab, zones, zid, flight_a).rename(columns=NICE)


def kpi_values():
    plant_ha = float(plantable_now().sum() * site.grid.cell_ha)
    seed = planner.seedlings_needed(plant_ha, 3.0, "square", REPLACEMENTS)["total"]
    big, young, _ = plants_current(dry_flight)
    total = (0 if big is None else len(big)) + (0 if young is None else len(young))
    first = ("Trees and young plants", f"{total:,}")
    nd = mean_ndvi(flight_a)
    return [first, ("Satellite NDVI", "-" if nd is None else f"{nd:.2f}"),
            ("Plantable area", f"{plant_ha:.1f} ha"), ("Seedlings (3 x 3 m + 15%)", f"{seed:,}")]


def build_package() -> bytes:
    from datetime import date as _date

    from plantmore import export as E

    g = site.grid
    files = {
        "plantable.tif": E.geotiff_bytes(plantable_now().astype("uint8"), g.transform, g.crs, None, ["plantable"]),
        "boundary.geojson": boundary_gdf.to_crs(4326).to_json(),
        "zones.csv": zones_now().to_csv(index=False),
    }
    months = ndvi_months()
    for mo in months:
        files[f"ndvi_{mo}.tif"] = ndvi_path(site_key, mo).read_bytes()
    if len(months) >= 2:
        a, b = get_ndvi(site_key, months[0], f"{site_key}-{boundary_name}"), get_ndvi(site_key, months[-1], f"{site_key}-{boundary_name}")
        files[f"ndvi_change_{months[0]}_to_{months[-1]}.tif"] = E.geotiff_bytes(
            (b[0] - a[0]).astype("float32"), b[1].transform, b[1].crs, None, ["NDVI change"])
    lo, hi = sorted([flight_a, flight_b])
    if lo != hi:
        cls = drone_change((site_key, boundary_name, lo, hi), site, lo, hi).copy()
        cls[site.inside & site.water] = WATER_CLASS
        files[f"vegetation_change_{lo}_to_{hi}.tif"] = E.geotiff_bytes(cls, g.transform, g.crs, 255,
                                                                        ["vegetation change class"])
    el = RESULTS / site_key / "elevation"
    if (el / "tree_tops.csv").exists():
        files["tree_crowns_height_model.csv"] = (el / "tree_tops.csv").read_bytes()
    if (el / "canopy_height_05m.tif").exists():
        files["canopy_height_05m.tif"] = (el / "canopy_height_05m.tif").read_bytes()
    pt = plants_table(dry_flight)
    files[f"plants_{dry_flight}.csv"] = pt.to_csv(index=False)
    files[f"plants_{dry_flight}.geojson"] = E.plants_geojson(pt)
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
    keep = [c for c in ["Zone", "Land (ha)", f"Mean NDVI {short(flight_a)}", "Plantable (ha)", "Seedlings", "Trees"]
            if c in z.columns]
    return z[keep]


def build_bulletin() -> bytes:
    from plantmore import export as E

    rgb = S.read_on_grid(RESULTS / site_key / flight_a / "rgb_display.tif", site.grid, bands=[1, 2, 3])
    rgb[:, ~site.inside] = np.nan
    big, young, pinfo = plants_current(flight_a)
    plants_note = None
    if pinfo:
        plants_note = (f"Trees (dark green) and young plants (lemon green). {short(flight_a)}: the {pinfo['carried']:,} plants mapped in "
                       f"{short(pinfo['earlier'])} that are still under canopy, plus {pinfo['new']:,} also seen in "
                       f"{short(flight_a)}. Plantable ground in orange.")
    before = None
    if flight_b != flight_a:
        rgb_b = S.read_on_grid(RESULTS / site_key / flight_b / "rgb_display.tif", site.grid, bands=[1, 2, 3])
        rgb_b[:, ~site.inside] = np.nan
        big_b, young_b = plants_for(flight_b)
        before = {"rgb": rgb_b, "big": None if big_b is None else big_b[["x", "y"]].to_numpy(float),
                  "young": None if young_b is None else young_b[["x", "y"]].to_numpy(float)}
    ndvi = {"a": ndvi_on_grid(site_key, flight_a, f"{site_key}-{boundary_name}"),
            "b": ndvi_on_grid(site_key, flight_b, f"{site_key}-{boundary_name}"),
            "water_a": sat_water_on_grid(site_key, flight_a, f"{site_key}-{boundary_name}"),
            "water_b": sat_water_on_grid(site_key, flight_b, f"{site_key}-{boundary_name}"),
            "inside": site.inside}
    lo, hi = sorted([flight_b, flight_a])
    ch = np.full(site.grid.shape, 255, "uint8")
    if lo != hi:
        cls = drone_change((site_key, boundary_name, lo, hi), site, lo, hi)
        ch = drone_change_display(cls)
    info = {"site": site_title(site_key), "flight_a": label(flight_a), "flight_b": label(flight_b),
            "dry_flight": label(dry_flight), "kpis": kpi_values(),
            "change_title": f"Vegetation change, {short(lo)} to {short(hi)} (drone)",
            "change_classes": [(k, name, "#%02x%02x%02x" % col[:3]) for k, name, col in ALL_CLASSES],
            "plants_note": plants_note,
            "notes": [f"Tree and seedling counts from {label(dry_flight)}; uncalibrated until checked in field plots.",
                      f"Plantable ground: under {OPEN_MAX_PCT}% green, {WATER_BUFFER_M} m from water, 1.5 m from "
                      "detected plants; roads and paths not removed.",
                      "Vegetation (NDVI): Sentinel-2 satellite, dry season, 10 m pixels. Change map: drone images, "
                      "green share averaged over about 5 m.",
                      f"Zones are temporary {BLOCK_M} m blocks until the department's zones are added."],
            "refs": ["Weinstein et al. 2020, Methods Ecol. Evol. 11:1743 (DeepForest)",
                     "Tucker 1979, Remote Sens. Environ. 8:127 (NDVI)",
                     "Drusch et al. 2012, Remote Sens. Environ. 120:25 (Sentinel-2)"]}
    pdf = E.bulletin_pdf(info, rgb, site.grid,
                         None if big is None else big[["x", "y"]].to_numpy(float),
                         None if young is None else young[["x", "y"]].to_numpy(float),
                         ch, plantable_now(), bulletin_zones(), ndvi, before=before)
    del rgb, before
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
                               f"GeoForest_bulletin_{site_key}_{flight_a}.pdf", "application/pdf", type="primary")
    with b:
        st.markdown("**Map data package (zip)**")
        st.caption("GeoTIFF maps (satellite NDVI and NDVI change, water, plantable ground, canopy height, tree height before "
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
                               f"GeoForest_data_{site_key}_{flight_a}.zip", "application/zip")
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


DEFAULT_REPO = "Patriciashomide/PlantMore"


def github_settings():
    """(token, repo, problem) from the app's secrets. Accepts a [github] section with token/repo, or a top-level
    GITHUB_TOKEN / github_token (+ optional GITHUB_REPO). Never shows a secret's value."""
    try:
        sec = {k: st.secrets[k] for k in st.secrets.keys()}
    except Exception:
        return None, None, "No secrets are set for this app (Streamlit Cloud: Manage app, Settings, Secrets)."
    token = repo = None
    g = sec.get("github") or sec.get("GITHUB")
    if hasattr(g, "get"):
        token = g.get("token") or g.get("TOKEN")
        repo = g.get("repo") or g.get("REPO")
    if hasattr(g, "get"):
        token = token or g.get("github_pat") or g.get("pat")
    token = (token or sec.get("GITHUB_TOKEN") or sec.get("github_token") or sec.get("github_pat")
             or sec.get("GITHUB_PAT") or sec.get("token"))
    repo = repo or sec.get("GITHUB_REPO") or sec.get("github_repo") or sec.get("repo") or DEFAULT_REPO
    if not token:
        names = ", ".join(sorted(sec)) or "none"
        return None, None, ("No GitHub token found in the app's secrets (secret names found: " + names + "). "
                            "Write it as:  [github]  token = \"...\"  repo = \"" + DEFAULT_REPO + "\".")
    repo = str(repo).strip().removeprefix("https://github.com/").removesuffix(".git").strip("/")
    return str(token).strip(), repo, None


def github_error(e, repo: str) -> str:
    code = getattr(e, "code", None)
    if code == 401:
        return "the token was refused (401): it is wrong or has expired. Make a new one."
    if code == 403:
        return ("the token has no permission to write (403). In the token settings give it Repository access to "
                f"{repo} and Contents: Read and write.")
    if code == 404:
        return (f"the repository '{repo}' was not found (404): check the repo name in the secrets, and that the token's "
                "Repository access includes it.")
    if code == 422:
        return "GitHub refused the file (422): a site with this name may already exist."
    return f"{type(e).__name__}: {e}"


def _upload_password():
    try:
        for k in ("upload_password", "UPLOAD_PASSWORD", "add_site_password"):
            if k in st.secrets:
                return str(st.secrets[k])
        app = st.secrets.get("app") if hasattr(st.secrets, "get") else None
        if hasattr(app, "get") and app.get("upload_password"):
            return str(app.get("upload_password"))
    except Exception:
        pass
    return None


CONTACT_EMAIL = "patriciashomide6@gmail.com"


def add_site_unlocked(what: str = "Adding a site") -> bool:
    """Starting processing needs the password set in the app's secrets (upload_password). Viewing needs none.
    When locked, a notice is shown and the form below is shown greyed out (see locked())."""
    import hmac

    if st.session_state.get("can_add"):
        return True
    pw = _upload_password()
    st.markdown(f"<div class='pm-lock'>🔒 <b>Password required.</b> Contact GeoForest: "
                f"<a href='mailto:{CONTACT_EMAIL}'>{CONTACT_EMAIL}</a></div>", unsafe_allow_html=True)
    if pw:
        typed = st.text_input("Password", type="password",
                              key="add-site-pw" if what == "Adding a site" else "an-pw")
        if typed:
            if hmac.compare_digest(typed.encode(), pw.encode()):
                st.session_state["can_add"] = True
                st.rerun()
            st.error("Wrong password.")
    return False


def locked(key: str, is_locked: bool):
    """A container whose contents are visible but cannot be clicked while locked."""
    return st.container(key=f"pmlocked-{key}" if is_locked else f"pmopen-{key}")


def remove_site_form():
    from plantmore.sites import delete_site

    removable = [k for k in sites if k != DEFAULT_SITE]
    if not removable:
        st.caption("No added sites to remove.")
        return
    key = st.selectbox("Site to remove", removable, format_func=site_title, key="rm-site")
    st.warning(f"This deletes {site_title(key)} and all its maps and results from the project. It cannot be undone "
               "here (the project's history on GitHub keeps a copy).")
    typed = st.text_input(f"Type {key} to confirm", key="rm-confirm")
    if st.button("Remove site", type="primary", disabled=typed.strip() != key, key="rm-go"):
        token, repo, problem = github_settings()
        if problem or not token:
            st.error(problem or "No GitHub token in the app's secrets.")
            return
        try:
            n = delete_site(key, repo, token)
            st.success(f"{site_title(key)} removed ({n} files). It disappears from the Forest Name list within a minute.")
        except Exception as e:
            st.error(f"Could not remove the site: {github_error(e, repo)}")


def track_new_site(max_minutes: int = 25):
    """Progress bar for a site just added: one step per satellite map as each is saved to the repository."""
    import time

    from plantmore.sites import github_list

    job = st.session_state.get("pending_site")
    token, repo, _ = github_settings()
    if not job or not token:
        return
    slug, title = job["slug"], job["title"]
    year_now = pd.Timestamp.today().year
    last = year_now if pd.Timestamp.today() >= pd.Timestamp(f"{year_now}-10-31") else year_now - 1
    n = max(last - job["from"] + 1, 1) if job["source"] != "drone" else 1
    bar = st.progress(0.02, text=f"{title}: starting…")
    t0 = time.time()
    while time.time() - t0 < max_minutes * 60:
        try:
            if job["source"] == "drone":
                done = int(any(x[:4].isdigit() for x in github_list(repo, token, f"results/{slug}")))
            else:
                done = len(github_list(repo, token, f"results/{slug}/satellite"))
        except Exception:
            done = 0
        frac = min(done / n, 1.0)
        if frac >= 1:
            bar.progress(1.0, text=f"{title}: ready")
            st.session_state.pop("pending_site", None)
            st.caption("It appears in the Forest Name list within a minute (refresh the page if needed).")
            return
        what = "processing drone images" if job["source"] == "drone" else f"{done} of {n} dry-season maps"
        bar.progress(0.02 + 0.98 * frac, text=f"{title}: {what}…")
        time.sleep(10)
    bar.progress(min(0.02 + 0.98 * frac, 0.99), text=f"{title}: still processing; check back later")


def page_add_site():
    from plantmore.sites import commit_files, package_zip, parse_drive_link, site_files

    st.subheader("Add a site")
    unlocked = add_site_unlocked()
    with locked("add", not unlocked):
        _add_site_body(unlocked)


def _add_site_body(unlocked: bool):
    from plantmore.sites import commit_files, package_zip, parse_drive_link, site_files

    if unlocked and st.session_state.get("pending_site"):
        track_new_site()
    with st.expander("Remove a site"):
        if unlocked:
            remove_site_form()
        else:
            st.caption("Password required.")
    st.markdown("Add another forest site. Choose what you have: drone images, a boundary for satellite monitoring, "
                "or both. Processing runs automatically on GitHub, then the site appears in the Forest Name list.")
    SOURCES = {"Drone images only": "drone", "Satellite only (boundary, no drone images)": "satellite",
               "Drone and satellite": "both"}
    choice = st.radio("What do you have for this site?", list(SOURCES), index=2, key="add-source",
                      help="Satellite only: upload the site boundary and get yearly dry-season vegetation (NDVI), "
                           "vegetated area, water and change maps from Sentinel-2, with no drone images needed. "
                           "Drone images add tree counts, plantable ground, seedling numbers and fine change maps.")
    source = SOURCES[choice]
    with st.form("add-site"):
        title = st.text_input("Site name", placeholder="e.g. Botanical Garden teak block")
        link, year, month, sat_from = None, 2026, 1, 2019
        if source in ("drone", "both"):
            link = st.text_input("Link to the drone images (Google Drive)",
                                 placeholder="https://drive.google.com/drive/folders/...",
                                 help="A Drive folder with one orthomosaic (GeoTIFF) per flight, with the month and "
                                      "year in the folder or file name (e.g. 'March_2026'), or a link to a single "
                                      "GeoTIFF. Share it as 'Anyone with the link can view'.")
            c = st.columns(2)
            year = c[0].selectbox("Flight year (single image only)", list(range(2015, 2031))[::-1],
                                  index=list(range(2015, 2031))[::-1].index(2026))
            month = c[1].selectbox("Flight month (single image only)", list(range(1, 13)),
                                   format_func=lambda m: MONTHS[m - 1])
        if source in ("satellite", "both"):
            sat_from = st.selectbox("Satellite maps from (dry season of)", list(range(2017, 2027)), index=5,
                                    help="One Sentinel-2 map per dry season (mid-December) from this year on; "
                                         "each new year is added automatically.")
        need = "required" if source == "satellite" else "optional: else the area the flights cover"
        bfile = st.file_uploader(f"Site boundary ({need}): zipped shapefile, KML/KMZ, GeoJSON or GeoPackage",
                                 type=["zip", "kml", "kmz", "geojson", "json", "gpkg"])
        go_ = st.form_submit_button("Check and add site", type="primary", disabled=not unlocked)
    if not go_ or not unlocked:
        return
    try:
        kind = parse_drive_link(link)[0] if source != "satellite" else None
        geojson = None
        if bfile is not None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / bfile.name
                p.write_bytes(bfile.getvalue())
                b = load_boundary(p)
            geojson = b.to_crs(4326).to_json()
            st.success(f"Boundary read: {b['area_ha'].iloc[0]:.2f} ha.")
        slug, files = site_files(title, link, geojson, f"{year}-{month:02d}" if kind == "file" else None,
                                 source=source, satellite_from=sat_from)
    except Exception as e:
        st.error(f"Please check the details: {e}")
        return
    existing = {p.name for p in (ROOT / "sites").glob("*")} | {p.name for p in RESULTS.glob("*")}
    if slug in existing:
        st.error(f"A site called '{slug}' already exists. Choose another name.")
        return
    token, repo, problem = github_settings()
    if problem:
        st.warning(problem)
    if token and repo:
        try:
            commit_files(files, repo, token, f"Add site {title}")
            st.session_state["pending_site"] = {"slug": slug, "title": title, "source": source,
                                                "from": int(sat_from)}
            track_new_site()
        except Exception as e:
            st.error(f"Could not save the site to GitHub: {github_error(e, repo)} Use the download below instead.")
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
    ("Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.", "10.1023/A:1010933404324",
     "Random Forest classification of the drone images (vegetation, no vegetation, water)"),
    ("Woebbecke, D. M., Meyer, G. E., Von Bargen, K., & Mortensen, D. A. (1995). Color indices for weed "
     "identification under various soil, residue, and lighting conditions. Transactions of the ASAE, 38(1), 259-269.",
     "10.13031/2013.27838", "Excess Green index (drone vegetation cover and change, seedlings)"),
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

- **Vegetation (NDVI)**: from Sentinel-2 satellite images (10 m), which carry a near-infrared band. NDVI =
  (near-infrared - red) / (near-infrared + red); about 0 for bare ground, about 0.8 for dense green leaves. Each
  map is a dry-season picture of the site. The drone's ordinary colour camera has no near-infrared band, so
  vegetation figures come from the satellite.
- **Water**: areas in hectares come from the satellite for each date (green and shortwave-infrared bands). The
  water layer on the drone map shows the open water seen in that flight's own image.
- **Larger trees**: crowns found with DeepForest, a pre-trained deep-learning crown detector, on 10 cm images.
  Each has a confidence score (0-1) for how sure the detector is.
- **Young trees and seedlings**: small, round, strongly green crowns (about 0.45-2.3 m across) found on the
  full-detail 3 cm image. Both counts are reliable in dry-season flights and uncalibrated until checked
  against hand counts. Crown size is width seen from above, not height.
- **Plants once the canopy has closed** (Dec 2026): crowns touch, so most plants can no longer be picked out
  one by one. The plants mapped in Nov 2022 whose spot is still green are carried forward, plus the trees and
  plants picked out in Dec 2026 that were not mapped in Nov 2022.
- **Vegetation map**: Random Forest classification (500 trees) of the drone images into vegetation, no
  vegetation and water, using the RGB bands, Excess Green and 5 m texture, trained on the labelled reference points.
- **Change**: post-classification comparison of the two drone flights: new vegetation, lost vegetation,
  vegetation in both years, no vegetation in either year, and water. The year between the flights (Dec 2024)
  comes from the satellite: vegetated where NDVI is at or above the level that reproduces the drone's vegetated
  area at the two flights.
- **Plantable ground**: open ground in a dry-season flight (when grass is brown), away from water and from every
  detected tree or seedling. Roads, paths and buildings inside the boundary are not separated yet.
- **Seedlings**: square spacing s gives 10,000 / s² per hectare (3 x 3 m = 1,111); triangular gives
  10,000 / (0.866 x s²); plus an allowance for replacing seedlings that die.
- **Vegetation indices**: one Sentinel-2 NDVI map per dry season (mid-December), every year from 2022, added
  automatically. Using the same season each year keeps the rains out of the comparison.
- **Tree crowns and heights** (Trees and species page): from the drone survey's surface model (DEM). These
  are counted separately from the detected plants on the maps, as a check on tree height. Ground level is estimated from the
  lowest visible points (lowest point per 5 m block, lowest block within 15 m, smoothed over 5 m); tree tops are
  high points at least 2 m above it and 1.5 m apart. Crowns that have grown together can show as one.
- **Tree height before planting**: the Meta and World Resources Institute 1 m canopy height map. Over this site
  it comes from satellite images of January 2020, so it shows the trees that stood before the 2022 planting and
  cannot see seedlings. Tall tree tops are its local high points, 5 m or taller and 3 m apart.
- **Trees and species page**: the crown count, heights and "new since 2020" come from the drone height model
  (tree tops at least 2 m tall and 1.5 m apart; a crown is new when the 2020 satellite height map had no canopy
  of 5 m or more there, otherwise older, mostly trees along the streams that stood before planting). The species
  table comes from the field inventory sample: "Sample share" is each species' share of the trees measured in
  the field (e.g. 35.2% of the sampled trees are Terminalia ivorensis); height, stem diameter and crown width are
  the sample's means. The drone cannot tell species apart, so "Estimated crowns" = new crowns x sample share,
  assuming the sample is representative. Heights use an estimated ground level; a bare-ground model (DTM) from
  the drone survey would replace it.
- **Green cover and greenness score** (drone image): a pixel is green when its Excess Green value
  (2G - R - B) / (R + G + B) is above 0.05. Green cover = share of the land that is green. The greenness score is
  the average Excess Green of the site; it is shown in the flight table below but is not a card, as NDVI from the
  satellite measures vegetation better.
- **NDVI figures** are averages over land: open water is left out because its NDVI is negative and would pull the
  average down. A figure that includes the dam's water is lower, most in Nov 2022 when the dam held more open
  water (about 0.50 instead of 0.57); in Dec 2026, with little open water, both are about 0.70. The latest dry
  season's map stays provisional until its 45-day window closes (end of January) and is updated weekly.

**Data**: drone orthomosaics (RGB, 2-4 cm) from the project's Google Drive folder, processed automatically
when a new flight is added; the survey's elevation model (DEM). Sentinel-2 Level-2A from Microsoft Planetary
Computer. Field inventory sample from the rehabilitation team.

**Settings fixed in the app**: tree confidence {MIN_SCORE}; open ground = less than {OPEN_MAX_PCT}% green;
{WATER_BUFFER_M} m from water; half a spacing from existing plants; {REPLACEMENTS:.0%} extra seedlings;
temporary {BLOCK_M} m blocks until the department's zones are added. Open ground (for plantable area) is read from
the drone image at 0.5 m: a cell is open when under {OPEN_MAX_PCT}% of it is green (Excess Green above 0.05).
""")
    references_block()
    if site is None:
        return
    acc = ROOT / "accuracy" / site_key / "accuracy_results.csv"
    if acc.exists():
        st.markdown("**Accuracy of the vegetation maps** (Random Forest; stratified random sample of 300 points, "
                    "50 per class per flight, labelled independently on the drone images; 5-fold spatial "
                    "cross-validation; area-weighted overall accuracy with 95% interval, Olofsson et al. 2014)")
        t = pd.read_csv(acc)
        t["Flight"] = t["Flight"].map(lambda f_: short(f_))
        t = t.apply(lambda c: c.map(lambda v: "" if pd.isna(v) else (f"{v:g}" if isinstance(v, float) else str(v))))
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.caption("Vegetation means green vegetation; dry grass and leafless shrubs count as no vegetation.")
    rows = pd.DataFrame([{"Flight": label(f),
                          "Image detail (cm)": round(100 * site.summaries[f].get("source_resolution_m", np.nan), 1),
                          "Area covered (ha)": round(site.summaries[f].get("mapped_area_ha", np.nan), 1),
                          "Green cover (%)": S.site_summary(site, f)["green_cover_pct_of_land"],
                          "Greenness score": round(site.summaries[f].get("exg_mean", np.nan), 3)}
                         for f in flights])
    st.markdown("**Drone flights used**")
    st.dataframe(rows, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ accuracy labelling

LABEL_CLASSES = ["Vegetation", "No vegetation", "Water"]


def _label_points() -> pd.DataFrame | None:
    p = ROOT / "accuracy" / site_key / "sample_key.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)[["point_id", "flight", "lat", "lon", "x", "y"]]   # the map's class is never shown


@st.cache_data(show_spinner=False, max_entries=64)
def _label_view(site: str, flight: str, x: float, y: float, half_m: float, px: int = 420):
    """Drone image around a point, with a 5 m circle and a centre mark."""
    import rasterio
    from PIL import Image, ImageDraw
    from rasterio.windows import from_bounds

    with rasterio.open(RESULTS / site / flight / "rgb_display.tif") as src:
        win = from_bounds(x - half_m, y - half_m, x + half_m, y + half_m, src.transform)
        arr = src.read([1, 2, 3], window=win, boundless=True, fill_value=255)
    img = Image.fromarray(np.clip(np.nan_to_num(arr, nan=255), 0, 255).astype("uint8").transpose(1, 2, 0))
    img = img.resize((px, px), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    c, r = px / 2, 5 / (2 * half_m) * px
    d.ellipse([c - r, c - r, c + r, c + r], outline=(255, 230, 0), width=3)
    d.line([c - 6, c, c + 6, c], fill=(255, 0, 0), width=2)
    d.line([c, c - 6, c, c + 6], fill=(255, 0, 0), width=2)
    return img


def page_labelling():
    st.subheader("Accuracy labelling")
    pts = _label_points()
    if pts is None:
        st.info("No accuracy sample for this site yet.")
        return
    st.markdown("Look at the ground **inside the yellow circle** (5 m around the point) and choose what it is. "
                "Vegetation: at least half of the ground green (trees, shrubs, grass, floating plants). "
                "No vegetation: bare soil, path, building, dry grass. Water: open water surface.")
    labels = st.session_state.setdefault("acc_labels", {})
    with st.expander("Continue earlier work (upload your labels CSV)"):
        up = st.file_uploader("Labels CSV downloaded from this page", type=["csv"], key="acc-upload")
        if up is not None and st.button("Load these labels", key="acc-load"):
            old = pd.read_csv(up)
            for r in old.itertuples(index=False):
                if isinstance(r.reference_class, str) and r.reference_class in LABEL_CLASSES:
                    labels[r.point_id] = {"reference_class": r.reference_class,
                                          "confidence": getattr(r, "confidence", "high"),
                                          "labelled_at": getattr(r, "labelled_at", "")}
            st.success(f"Loaded {len(old)} labels.")
    flights_s = sorted(pts["flight"].unique())
    fl = st.segmented_control("Flight", flights_s, default=flights_s[0], format_func=short, key="acc-flight") or flights_s[0]
    sub = pts[pts["flight"] == fl].sort_values("point_id").reset_index(drop=True)
    done = sub["point_id"].isin(labels.keys()).sum()
    st.progress(done / len(sub), text=f"{short(fl)}: {done} of {len(sub)} labelled")
    ids = list(sub["point_id"])
    key_i = f"acc-i-{fl}"
    if key_i not in st.session_state:
        todo = [i for i, pid in enumerate(ids) if pid not in labels]
        st.session_state[key_i] = todo[0] if todo else 0
    i = st.session_state[key_i]
    r = sub.iloc[i]
    pid = r["point_id"]
    c = st.columns([3, 2])
    with c[0]:
        v = st.columns(2)
        v[0].image(_label_view(site_key, fl, r["x"], r["y"], 15), caption=f"{pid}: 30 m across", use_container_width=True)
        v[1].image(_label_view(site_key, fl, r["x"], r["y"], 50), caption="100 m across (context)",
                   use_container_width=True)
    with c[1]:
        st.markdown(f"### Point {pid}  ({i + 1} of {len(ids)})")
        cur = labels.get(pid)
        if cur:
            st.caption(f"Labelled: {cur['reference_class']} ({cur['confidence']} confidence)")
        unsure = st.checkbox("Not sure (low confidence)", key=f"acc-unsure-{pid}")

        def choose(cls):
            labels[pid] = {"reference_class": cls, "confidence": "low" if unsure else "high",
                           "labelled_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}
            nxt = [j for j in list(range(i + 1, len(ids))) + list(range(0, i)) if ids[j] not in labels]
            st.session_state[key_i] = nxt[0] if nxt else i

        for cls in LABEL_CLASSES:
            st.button(cls, key=f"acc-{cls}-{pid}", on_click=choose, args=(cls,), use_container_width=True,
                      type="primary" if cur and cur["reference_class"] == cls else "secondary")
        n = st.columns(2)
        n[0].button("Previous", key="acc-prev", use_container_width=True, disabled=i == 0,
                    on_click=lambda: st.session_state.__setitem__(key_i, max(i - 1, 0)))
        n[1].button("Next", key="acc-next", use_container_width=True, disabled=i == len(ids) - 1,
                    on_click=lambda: st.session_state.__setitem__(key_i, min(i + 1, len(ids) - 1)))
        jump = st.selectbox("Go to point", ids, index=i, key=f"acc-jump-{fl}-{i}")
        if jump != pid:
            st.session_state[key_i] = ids.index(jump)
            st.rerun()
    out = pts[["point_id", "flight", "lat", "lon"]].copy()
    out["reference_class"] = out["point_id"].map(lambda p_: labels.get(p_, {}).get("reference_class", ""))
    out["confidence"] = out["point_id"].map(lambda p_: labels.get(p_, {}).get("confidence", ""))
    out["labelled_at"] = out["point_id"].map(lambda p_: labels.get(p_, {}).get("labelled_at", ""))
    total = (out["reference_class"] != "").sum()
    st.download_button(f"Download labels CSV ({total} of {len(out)} points labelled)", out.to_csv(index=False).encode(),
                       f"GeoForest_accuracy_labels_{site_key}.csv", "text/csv", type="primary", key="acc-dl")
    st.caption("Labels stay in this browser tab only: download the CSV before closing the page or when stopping, "
               "and upload it above to continue later. Send the finished CSV for the accuracy figures.")


# ------------------------------------------------------------------ sites monitored by satellite only

def sat_vegetated(month: str):
    """(vegetated ha, land ha, water ha) on the 10 m satellite map: vegetated where NDVI >= DEFAULT_VEG_NDVI."""
    n = get_ndvi(site_key, month, f"{site_key}-{boundary_name}")
    if n is None:
        return None
    a, g, info, _ = n
    px = g.res ** 2 / 10_000
    ok = np.isfinite(a)
    return float((ok & (a >= DEFAULT_VEG_NDVI)).sum() * px), float(ok.sum() * px), info.get("water_ha")


def sat_classes(month: str) -> dict | None:
    """Mean NDVI and the area (ha) in each NDVI class on the 10 m satellite map, water left out."""
    n = get_ndvi(site_key, month, f"{site_key}-{boundary_name}")
    if n is None:
        return None
    a, g, info, _ = n
    px = g.res ** 2 / 10_000
    v = a[np.isfinite(a)]
    return {"mean": float(v.mean()) if v.size else None, "dense": float((v >= NDVI_DENSE).sum() * px),
            "moderate": float(((v >= NDVI_MODERATE) & (v < NDVI_DENSE)).sum() * px),
            "sparse": float((v < NDVI_MODERATE).sum() * px), "land": float(v.size * px), "water": info.get("water_ha")}


SAT_NOTE = ("Satellite-only site: vegetation is reported as NDVI and NDVI classes. A vegetation area needs a cut-off "
            "calibrated for the site with drone images (as at Awba Dam), because typical NDVI differs between "
            "vegetation types, for example savanna and plantation.")


def page_sat_overview():
    months = ndvi_months()
    if not months:
        st.info("The satellite maps for this site are being made. They are added automatically, one per dry season; "
                "check back shortly.")
        return
    first, last = months[0], months[-1]
    c0, cl = sat_classes(first), sat_classes(last)
    v0, vl = c0["mean"], cl["mean"]
    same = first == last
    c = st.columns(4)
    c[0].metric(f"Satellite NDVI {short(last)}", "-" if vl is None else f"{vl:.2f}",
                None if v0 is None or vl is None or same else f"{vl - v0:+.2f} since {short(first)}",
                help="Average NDVI of the site's land, dry season. 0 = bare ground, about 0.8 = dense green leaves.")
    c[1].metric(f"Dense vegetation {short(last)}", f"{cl['dense']:.0f} ha",
                None if same else f"{cl['dense'] - c0['dense']:+.0f} ha since {short(first)}",
                help=f"10 m pixels with NDVI of {NDVI_DENSE} or more.")
    c[2].metric(f"Moderate vegetation {short(last)}", f"{cl['moderate']:.0f} ha",
                None if same else f"{cl['moderate'] - c0['moderate']:+.0f} ha since {short(first)}",
                help=f"NDVI {NDVI_MODERATE} to {NDVI_DENSE}.")
    c[3].metric(f"Water {short(last)}", "-" if cl["water"] is None else f"{cl['water']:.1f} ha",
                help="Open water from the satellite.")
    views = (["Slide to compare"] if first != last else []) + [f"NDVI {short(last)}"] + \
            ([f"NDVI {short(first)}"] if first != last else [])
    view = st.segmented_control("Map view", views, default=views[0], key="view-sat-overview",
                                label_visibility="collapsed") or views[0]
    if view == "Slide to compare":
        na, nb = (get_ndvi(site_key, x, f"{site_key}-{boundary_name}") for x in (last, first))
        a_url = ndvi_overlay(("ndvi", last, site_key, boundary_name), na[0], na[1])[0]
        b_url = ndvi_overlay(("ndvi", first, site_key, boundary_name), nb[0], nb[1])[0]
        compare_images(a_url, b_url, f"NDVI {short(last)}", f"NDVI {short(first)}", 520,
                       f"Left: satellite NDVI {short(first)}. Right: {short(last)}. Drag the handle to compare "
                       "(red = bare or dry, green = dense green vegetation).")
    else:
        mo = last if view == f"NDVI {short(last)}" else first
        n = get_ndvi(site_key, mo, f"{site_key}-{boundary_name}")
        m = base_map(None, 520)
        add_overlay(m, ndvi_overlay(("ndvi", mo, site_key, boundary_name), n[0], n[1]), f"Satellite NDVI {short(mo)}",
                    opacity=0.85)
        add_sat_water(m, n[3], n[1])
        add_boundary(m, boundary_gdf)
        show_map(m, key=f"sat-ov-{mo}", height=520)
    a, b = st.columns(2)
    with a:
        dry_season_chart(months, title="Dry-season NDVI by year (satellite)")
    with b:
        cover_donut(last)


def page_sat_change():
    st.subheader("Change analysis (satellite)")
    months = ndvi_months()
    if len(months) < 2:
        st.info("Change needs at least two dry seasons. More are added automatically each year.")
        return
    rows = []
    for mo in months:
        c = sat_classes(mo)
        rows.append({"Dry season": short(mo), "Mean NDVI": round(c["mean"], 3),
                     f"Dense, NDVI {NDVI_DENSE}+ (ha)": round(c["dense"]),
                     f"Moderate, {NDVI_MODERATE}-{NDVI_DENSE} (ha)": round(c["moderate"]),
                     f"Sparse or bare, <{NDVI_MODERATE} (ha)": round(c["sparse"]),
                     "Water (ha)": c["water"]})
    df = pd.DataFrame(rows)
    df["Change in mean NDVI"] = df["Mean NDVI"].diff().round(3)
    mid = middle_month(months)
    picks = sorted({months[0], months[-1]} | ({mid} if mid else set()))
    cols = st.columns(len(picks))
    for col, mo in zip(cols, picks):
        r = df[df["Dry season"] == short(mo)].iloc[0]
        base = df.iloc[0]["Mean NDVI"]
        col.metric(f"Mean NDVI {short(mo)}", f"{r['Mean NDVI']:.2f}",
                   None if mo == months[0] else f"{r['Mean NDVI'] - base:+.2f} since {short(months[0])}")
    views = {f"NDVI {short(a)} to {short(b)}": (a, b) for a, b in ndvi_pairs(months)}
    names = list(views)
    view = st.segmented_control("Change map", names, default=names[0], key="sat-only-change",
                                label_visibility="collapsed") or names[0]
    ndvi_change_view(*views[view], "sat-only")
    fig = go.Figure()
    for name, col in [(f"Dense, NDVI {NDVI_DENSE}+ (ha)", "#1f6b45"), (f"Moderate, {NDVI_MODERATE}-{NDVI_DENSE} (ha)", "#7cc36a"),
                      (f"Sparse or bare, <{NDVI_MODERATE} (ha)", "#d9c58f")]:
        fig.add_bar(x=df["Dry season"], y=df[name], name=name.split(" (")[0], marker_color=col)
    fig.update_layout(barmode="stack", height=320, margin=dict(l=10, r=10, t=40, b=10), yaxis_title="ha",
                      title="NDVI classes by dry season", legend=dict(orientation="h", y=1.15, x=1, xanchor="right"))
    st.plotly_chart(fig, use_container_width=True)
    show = df.copy()
    show["Change in mean NDVI"] = ["-" if pd.isna(v) else f"{v:+.3f}" for v in df["Change in mean NDVI"]]
    st.dataframe(show, hide_index=True, use_container_width=True)
    st.caption(SAT_NOTE + " Year-to-year differences also follow rainfall and dry-season fires.")


def page_sat_downloads():
    import io
    import zipfile

    st.subheader("Downloads")
    months = ndvi_months()
    rows = []
    for mo in months:
        c = sat_classes(mo)
        rows.append({"dry_season": mo, "mean_ndvi": round(c["mean"], 4), "dense_ha": round(c["dense"], 1),
                     "moderate_ha": round(c["moderate"], 1), "sparse_or_bare_ha": round(c["sparse"], 1),
                     "water_ha": c["water"]})
    table = pd.DataFrame(rows)
    st.download_button("NDVI summary by dry season (CSV)", table.to_csv(index=False), f"ndvi_by_year_{site_key}.csv",
                       "text/csv", type="primary")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for mo in months:
            p = ndvi_path(site_key, mo)
            if p is not None and Path(p).exists():
                z.write(p, f"ndvi_{mo}.tif")
        z.writestr("ndvi_by_year.csv", table.to_csv(index=False))
        z.writestr("site_boundary.geojson", boundary_gdf.to_crs(4326).to_json())
        z.writestr("README.txt", f"GeoForest data package: {site_title(site_key)}\n\n"
                   "ndvi_<YYYY-MM>.tif : Sentinel-2, 10 m, one per dry season. Band 1 NDVI, band 2 number of clear looks,\n"
                   "  band 3 share of looks that are water, band 4 median MNDWI (water where above -0.2).\n"
                   "ndvi_by_year.csv : mean NDVI and area in each NDVI class (dense 0.6+, moderate 0.4-0.6, sparse <0.4).\n"
                   "site_boundary.geojson : the site boundary (WGS 84).\n")
    st.download_button("Map package (zip: NDVI GeoTIFF for every dry season, table, boundary)", buf.getvalue(),
                       f"GeoForest_{site_key}_satellite.zip", "application/zip")
    st.dataframe(table, hide_index=True, use_container_width=True)


def page_sat_about():
    st.subheader("About and methods")
    st.markdown(f"""
This site is monitored by **satellite only** (no drone images). Each dry season (mid-December) a Sentinel-2 map
is made automatically: the median of the clear scenes within about 45 days, on 10 m pixels.

- **NDVI** = (near-infrared - red) / (near-infrared + red): about 0 for bare ground, about 0.8 for dense green leaves.
- **NDVI classes**: dense (0.6 or more), moderate (0.4 to 0.6), sparse or bare (below 0.4). A vegetation area in
  hectares needs a cut-off calibrated for the site with drone images (as at Awba Dam), because typical NDVI differs
  between vegetation types.
- **Water**: median MNDWI (green and shortwave-infrared bands) above -0.2.
- **Change**: difference in NDVI between two dry seasons; greener or less green by 0.1 or more.

Tree counts, plantable ground and seedling numbers need drone images. To add them, add a drone image link to this
site (Add a site, "Drone and satellite").
""")
    references_block()



# ---------------------------------------------------------------- Image analysis (automatic processing)

ANALYSIS_DIR = RESULTS / "analysis"
WDPA_URL = "https://services5.arcgis.com/Mj0hjvkNtV7NRhA7/arcgis/rest/services/WDPA_v0/FeatureServer/1/query"


def wdpa_search(text: str, iso3: str = "") -> list[dict]:
    """Protected areas whose name contains `text` (WDPA, UNEP-WCMC, public ArcGIS service)."""
    import urllib.parse
    import urllib.request

    t = text.replace("'", "''").strip()
    where = f"(UPPER(name) LIKE UPPER('%{t}%') OR UPPER(name_eng) LIKE UPPER('%{t}%'))"
    if iso3.strip():
        where += f" AND iso3 = '{iso3.strip().upper()[:3]}'"
    q = urllib.parse.urlencode({"where": where, "outFields": "site_id,name,desig_eng,iso3,gis_area",
                                "returnGeometry": "false", "resultRecordCount": 50, "f": "json"})
    with urllib.request.urlopen(f"{WDPA_URL}?{q}", timeout=20) as r:
        data = json.loads(r.read())
    return [f["attributes"] for f in data.get("features", [])]


def wdpa_boundary(site_id: int):
    import urllib.parse
    import urllib.request

    q = urllib.parse.urlencode({"where": f"site_id = {int(site_id)}", "outFields": "site_id,name", "outSR": 4326,
                                "returnGeometry": "true", "f": "geojson"})
    with urllib.request.urlopen(f"{WDPA_URL}?{q}", timeout=60) as r:
        gj = r.read().decode()
    g = gpd.read_file(io.StringIO(gj))
    if g.empty:
        raise ValueError("WDPA returned no shape for this area")
    return g[["geometry"]].dissolve()


def png_data_url(path) -> str:
    import base64

    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def github_text(repo, token, path) -> str | None:
    import base64
    import urllib.error
    import urllib.request

    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/contents/{path}?ref=main",
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "User-Agent": "geoforest"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return base64.b64decode(json.loads(r.read())["content"]).decode()
    except urllib.error.HTTPError:
        return None


def track_analysis(max_minutes: int = 90):
    import time

    job = st.session_state.get("pending_analysis")
    token, repo, _ = github_settings()
    if not job or not token:
        return
    bar = st.progress(0.02, text=f"{job['title']}: waiting for the processing server…")
    t0 = time.time()
    while time.time() - t0 < max_minutes * 60:
        txt = github_text(repo, token, f"results/analysis/{job['id']}/status.json")
        s = json.loads(txt) if txt else {}
        if s.get("state") == "done":
            bar.progress(1.0, text=f"{job['title']}: ready")
            st.session_state.pop("pending_analysis", None)
            st.success("Done. The results appear below within a minute (refresh the page if needed).")
            return
        if s.get("state") == "failed":
            bar.progress(1.0, text=f"{job['title']}: stopped")
            st.session_state.pop("pending_analysis", None)
            st.error(f"The analysis stopped: {s.get('error', 'unknown error')}")
            return
        if s:
            frac = 0.05 + 0.9 * s.get("done", 0) / max(s.get("total", 1), 1)
            bar.progress(min(frac, 0.95), text=f"{job['title']}: {s.get('step', 'working')}…")
        time.sleep(15)
    st.info("Still running. Check back later; the results will appear in the list below.")


def new_analysis_form():
    from plantmore import analysis as AN
    from plantmore.aoi import load_boundary
    from plantmore.sites import commit_files, slugify

    if st.session_state.get("pending_analysis"):
        track_analysis()
        return
    unlocked = add_site_unlocked("Starting an analysis")
    with locked("analysis", not unlocked):
        _analysis_form_body(unlocked)


def _analysis_form_body(unlocked: bool):
    from plantmore import analysis as AN
    from plantmore.aoi import load_boundary
    from plantmore.sites import commit_files, slugify

    title = st.text_input("Name of the analysis", placeholder="e.g. Omo Forest Reserve land cover")
    src = st.radio("Boundary", ["Upload a file", "Search the World Database on Protected Areas (WDPA)"],
                   horizontal=True, key="an-src")
    bnd = None
    if src == "Upload a file":
        f = st.file_uploader("Zipped shapefile, KML/KMZ, GeoJSON or GeoPackage",
                             type=["zip", "kml", "kmz", "geojson", "json", "gpkg"], key="an-file")
        if f is not None:
            try:
                with tempfile.TemporaryDirectory() as td:
                    p = Path(td) / f.name
                    p.write_bytes(f.getvalue())
                    bnd = load_boundary(p)
            except Exception as e:
                st.error(f"Could not read the boundary: {e}")
    else:
        c1, c2, c3 = st.columns([3, 1, 1])
        q = c1.text_input("Protected area name", placeholder="e.g. Omo, Kainji, Old Oyo", key="an-wq")
        iso = c2.text_input("Country (ISO3, optional)", value="NGA", key="an-iso")
        if c3.button("Search", key="an-wsearch") and q.strip():
            try:
                st.session_state["wdpa_hits"] = wdpa_search(q, iso)
            except Exception as e:
                st.error(f"WDPA search failed: {type(e).__name__}: {e}")
        hits = st.session_state.get("wdpa_hits") or []
        if hits:
            lab = {f"{h['name']} ({h.get('desig_eng') or ''}, {h.get('iso3')}, {h.get('gis_area') or 0:,.1f} km²)":
                   h["site_id"] for h in hits}
            pick = st.selectbox("Protected area", list(lab), key="an-wpick")
            sid = lab[pick]
            if st.session_state.get("wdpa_id") != sid:
                try:
                    st.session_state["wdpa_shape"] = wdpa_boundary(sid).to_json()
                    st.session_state["wdpa_id"] = sid
                except Exception as e:
                    st.error(f"Could not fetch the boundary: {e}")
            if st.session_state.get("wdpa_shape"):
                bnd = gpd.read_file(io.StringIO(st.session_state["wdpa_shape"]))
                if not title:
                    title = pick.split(" (")[0]
        elif "wdpa_hits" in st.session_state:
            st.caption("No protected area found with that name.")
    if bnd is not None:
        ha = float(bnd.to_crs(bnd.estimate_utm_crs()).area.sum() / 1e4)
        x0, y0, x1, y1 = bnd.to_crs(4326).total_bounds
        m = folium.Map(location=[(y0 + y1) / 2, (x0 + x1) / 2], tiles=None, control_scale=True)
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery").add_to(m)
        folium.GeoJson(bnd.to_crs(4326), style_function=lambda f: {"color": "#ffd400", "weight": 2,
                                                                    "fill": False}).add_to(m)
        m.fit_bounds([[y0, x0], [y1, x1]])
        show_map(m, key="an-preview", height=320)
        res = next((r for lim, r in AN.RES_STEPS if ha <= lim), None)
        (st.success if res else st.error)(
            f"Boundary: {ha:,.1f} ha" + (f", processed at {res:.0f} m pixels" if res else
                                         f" (the limit is {AN.MAX_HA:,} ha)"))

    this_year = pd.Timestamp.today().year
    last = this_year if pd.Timestamp.today() >= pd.Timestamp(f"{this_year}-10-31") else this_year - 1
    c1, c2 = st.columns(2)
    years = c1.multiselect("Years (one image per year)", list(range(2017, last + 1)), default=[2021, last],
                           key="an-years")
    season = c2.selectbox("Season of the image", ["Dry season (December)", "Rainy season (July)"], key="an-season")
    st.markdown("**Processes**")
    procs = [k for k, lab in AN.PROCESSES.items() if st.checkbox(lab, value=True, key=f"an-p-{k}")]
    margin = AN.DEFAULT_MARGIN_PCT
    if "accuracy" in procs:
        margin = st.select_slider(
            "Accuracy precision (sets how many points to label)", options=[10.0, 7.5, 5.0, 4.0, 3.0],
            value=AN.DEFAULT_MARGIN_PCT, format_func=lambda m: f"± {m:g}%", key="an-margin",
            help="Margin of error of overall accuracy at 95% confidence. ± 5% is the usual choice (about 200 "
                 "points); ± 3% needs about 550. Every class gets at least 50 points (Olofsson et al. 2014).")
    crit, excl = {}, []
    if "mca" in procs:
        with st.expander("Multi-criteria analysis settings", expanded=True):
            goal = st.text_input("What is the analysis for?", placeholder="e.g. Priority areas for conservation",
                                 key="an-goal")
            st.caption("Each criterion is scaled from 0 to 1 within the area; the score is the weighted average. "
                       "Weight 0 leaves a criterion out.")
            for k, (lab, d, w) in AN.CRITERIA.items():
                a, b, c = st.columns([3, 1, 2])
                a.markdown(f"{lab}")
                wt = b.number_input("Weight", 0.0, 10.0, float(w), 0.5, key=f"an-w-{k}", label_visibility="collapsed")
                dr = c.selectbox("Better when", ["lower", "higher"], index=0 if d == "lower" else 1, key=f"an-d-{k}",
                                 label_visibility="collapsed", format_func=lambda x: f"better when {x}")
                crit[k] = {"weight": wt, "direction": dr}
            excl = st.multiselect("Leave out these land covers (constraints)", [v[0] for v in AN.LULC.values()],
                                  default=["Water", "Built-up"], key="an-excl")
    if not st.button("Run the analysis", type="primary", key="an-go", disabled=not unlocked) or not unlocked:
        return
    problems = []
    if not title.strip():
        problems.append("give the analysis a name")
    if bnd is None:
        problems.append("add a boundary")
    if not years:
        problems.append("choose at least one year")
    if not procs:
        problems.append("tick at least one process")
    if "mca" in procs and not any(v["weight"] > 0 for v in crit.values()):
        problems.append("give at least one criterion a weight above 0")
    if problems:
        st.error("Please " + "; ".join(problems) + ".")
        return
    jid = f"{slugify(title)[:40]}-{pd.Timestamp.utcnow():%Y%m%d%H%M}"
    import yaml

    job = {"id": jid, "title": title.strip(), "years": sorted(int(y) for y in years), "processes": procs,
           "center": "12-15" if season.startswith("Dry") else "07-15"}
    if "mca" in procs:
        job["mca"] = {"criteria": crit, "exclude": excl, "goal": st.session_state.get("an-goal", "").strip()}
    if "accuracy" in procs:
        job["accuracy"] = {"margin_pct": float(margin)}
    files = {f"analysis_jobs/{jid}.yaml": yaml.safe_dump(job, sort_keys=False).encode(),
             f"analysis_jobs/{jid}.geojson": bnd.to_crs(4326)[["geometry"]].to_json().encode()}
    token, repo, problem = github_settings()
    if problem or not token:
        st.error(problem or "No GitHub token in the app's secrets.")
        return
    try:
        commit_files(files, repo, token, f"Image analysis {title}")
    except Exception as e:
        st.error(f"Could not start the analysis: {github_error(e, repo)}")
        return
    st.session_state["pending_analysis"] = {"id": jid, "title": title.strip()}
    track_analysis()


NOT_SURE = "Not sure / can't tell"


def _square(lat, lon, res_m):
    """Corners of the image pixel around a point (lat/lon), for the labelling map."""
    import math

    dlat = res_m / 2 / 111_320
    dlon = res_m / 2 / (111_320 * max(math.cos(math.radians(lat)), 0.01))
    return [[lat - dlat, lon - dlon], [lat - dlat, lon + dlon], [lat + dlat, lon + dlon], [lat + dlat, lon - dlon]]


def analysis_labelling(out: Path, s: dict):
    """Label the accuracy points in the app (blind to the map class), with live area-weighted accuracy."""
    from plantmore import analysis as AN

    pts = pd.read_csv(out / "points_to_label.csv", dtype={"reference_class": str}).fillna("")
    key = pd.read_csv(out / "sample_key.csv")
    yr = s["outputs"]["points_to_label"]["year"]
    areas = s["numbers"][f"lulc_ha_{yr}"]
    classes = list(areas) + [NOT_SURE]
    res = float(s.get("res_m", 10))
    store = st.session_state.setdefault("an_labels", {}).setdefault(out.name, {})
    saved = out / "labels.csv"
    if saved.exists() and not st.session_state.get(f"an-loaded-{out.name}"):
        for r in pd.read_csv(saved, dtype=str).fillna("").itertuples(index=False):
            if r.reference_class:
                store.setdefault(r.point_id, r.reference_class)
        st.session_state[f"an-loaded-{out.name}"] = True

    st.markdown(f"Look at the ground **inside the yellow square** (one {res:.0f} m image pixel) and choose the land "
                f"cover you see. The map's own class is hidden so that your labels are independent. The background "
                f"is recent high-resolution imagery, which may be from a different date than the {yr} image: label "
                f"what was most likely there in {yr}, or choose '{NOT_SURE}'.")
    ids = list(pts["point_id"])
    done = sum(1 for p_ in ids if p_ in store)
    st.progress(done / max(len(ids), 1), text=f"{done} of {len(ids)} points labelled")
    ki = f"an-i-{out.name}"
    if ki not in st.session_state:
        todo = [i for i, p_ in enumerate(ids) if p_ not in store]
        st.session_state[ki] = todo[0] if todo else 0
    i = min(st.session_state[ki], len(ids) - 1)
    r = pts.iloc[i]
    pid = r["point_id"]
    c = st.columns([3, 2])
    with c[0]:
        m = folium.Map(location=[r["lat"], r["lon"]], zoom_start=18, max_zoom=20, tiles=None, control_scale=True)
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery", max_zoom=20, max_native_zoom=19).add_to(m)
        folium.Polygon(_square(r["lat"], r["lon"], res), color="#ffd400", weight=3, fill=False).add_to(m)
        folium.Circle([r["lat"], r["lon"]], radius=max(res * 3, 30), color="#ffffff", weight=1, dash_array="4",
                      fill=False).add_to(m)
        show_map(m, key=f"an-lab-map-{out.name}-{pid}", height=440)
        st.caption(f"{pid}: {r['lat']:.6f}, {r['lon']:.6f} (the dashed circle helps you find the square when zoomed out)")
    with c[1]:
        st.markdown(f"#### Point {pid} ({i + 1} of {len(ids)})")
        cur = store.get(pid)
        if cur:
            st.caption(f"Labelled: {cur}")

        def choose(cls):
            store[pid] = cls
            nxt = [j for j in list(range(i + 1, len(ids))) + list(range(0, i)) if ids[j] not in store]
            st.session_state[ki] = nxt[0] if nxt else i

        for cls in classes:
            st.button(cls, key=f"an-c-{out.name}-{pid}-{cls}", on_click=choose, args=(cls,), use_container_width=True,
                      type="primary" if cur == cls else "secondary")
        n2 = st.columns(2)
        n2[0].button("Previous", key=f"an-prev-{out.name}", use_container_width=True, disabled=i == 0,
                     on_click=lambda: st.session_state.__setitem__(ki, max(i - 1, 0)))
        n2[1].button("Next", key=f"an-next-{out.name}", use_container_width=True, disabled=i == len(ids) - 1,
                     on_click=lambda: st.session_state.__setitem__(ki, min(i + 1, len(ids) - 1)))

    lab = pts[["point_id", "lon", "lat"]].copy()
    lab["reference_class"] = lab["point_id"].map(lambda p_: store.get(p_, ""))
    usable = lab[(lab.reference_class != "") & (lab.reference_class != NOT_SURE)]
    plan = s["outputs"]["points_to_label"].get("plan")
    planned = key["map_class"].value_counts().to_dict()
    min_pc = (plan or {}).get("min_per_class", AN.MIN_PER_CLASS)
    need = {c: min(min_pc, n) for c, n in planned.items()}
    got = usable.merge(key, on="point_id")["map_class"].value_counts().to_dict()
    short_cls = [c for c in planned if got.get(c, 0) < need[c]]
    attempted = int((lab.reference_class != "").sum())
    valid = attempted == len(lab) and not short_cls
    margin = (plan or {}).get("margin_pct")
    if valid:
        st.success(f"Sample complete: {len(usable)} usable labels" +
                   (f", sized for ± {margin:g}% at 95% confidence" if margin else "") +
                   ", every class has at least its minimum. The accuracy below is final.")
    else:
        st.warning(f"Preliminary: {attempted} of {len(lab)} points labelled" +
                   (f" (sample sized for ± {margin:g}% at 95% confidence)" if margin else "") +
                   (". Classes still below their minimum: " + ", ".join(short_cls) if short_cls else "") + ".")
    if len(usable) >= 10:
        oa, ci, t = AN.olofsson(usable, key, areas)
        k1, k2 = st.columns([1, 2])
        k1.metric("Overall accuracy (area-weighted)" + ("" if valid else ", preliminary"), f"{oa}% ± {ci}",
                  help=f"From {len(usable)} labelled points (Olofsson et al. 2014); '{NOT_SURE}' points are left out.")
        t = t.merge(pd.DataFrame({"Class": list(planned), "Points planned": list(planned.values())}), on="Class",
                    how="right")
        t = t[["Class", "Points planned", "Points", "User's accuracy (%)"]].rename(columns={"Points": "Labelled"})
        t["Labelled"] = t["Labelled"].fillna(0).astype(int)
        t = pd.concat([t, pd.DataFrame([{"Class": "Overall (area-weighted)", "Points planned": int(t["Points planned"].sum()),
                                         "Labelled": int(t["Labelled"].sum()), "User's accuracy (%)": f"{oa} ± {ci}"}])],
                      ignore_index=True)
        t["User's accuracy (%)"] = t["User's accuracy (%)"].map(lambda v: "" if pd.isna(v) else str(v))
        k2.dataframe(t, hide_index=True, use_container_width=True)
    else:
        st.caption("A preliminary accuracy is shown once 10 points are labelled.")
    if plan:
        st.caption(f"Number of points: {plan['formula_n']} from the precision target (Olofsson et al. 2014, "
                   f"standard error {plan['target_se']}), at least {min_pc} per class, the rest shared by mapped "
                   f"area: {plan['total']} points in all.")

    a1, a2, a3 = st.columns(3)
    a1.download_button(f"Download labels ({done} of {len(ids)})",
                       _with_methods({f"{out.name}_labels.csv": lab.to_csv(index=False)}, AN.methods_text(s)),
                       f"{out.name}_labels.zip", "application/zip", key=f"an-dl-{out.name}")
    if a2.button("Save labels to the project", key=f"an-save-{out.name}",
                 help="Keeps the labels with this analysis so anyone can continue or see the accuracy"):
        token, repo, problem = github_settings()
        if not st.session_state.get("can_add"):
            st.warning("Saving needs the team's password: enter it under 'New analysis' first.")
        elif problem or not token:
            st.error(problem or "No GitHub token in the app's secrets.")
        else:
            from plantmore.sites import commit_files

            try:
                commit_files({f"results/analysis/{out.name}/labels.csv": lab.to_csv(index=False).encode()}, repo, token,
                             f"Labels for analysis {out.name} ({done} points)")
                st.success("Saved. They load automatically for anyone who opens this analysis (after the app updates).")
            except Exception as e:
                st.error(f"Could not save: {github_error(e, repo)}")
    with a3.popover("Other ways"):
        st.download_button("Points for Google Earth (KML + CSV + methods)",
                           _with_methods({f"{out.name}_points.kml": (out / "points_to_label.kml").read_bytes(),
                                          f"{out.name}_points.csv": (out / "points_to_label.csv").read_bytes()},
                                         AN.methods_text(s)), f"{out.name}_points.zip", "application/zip",
                           key=f"an-kml-{out.name}")
        up = st.file_uploader("Load labels from a CSV", type=["csv"], key=f"an-up-{out.name}")
        if up is not None and st.button("Load", key=f"an-load-{out.name}"):
            for rr in pd.read_csv(up, dtype=str).fillna("").itertuples(index=False):
                if getattr(rr, "reference_class", ""):
                    store[rr.point_id] = rr.reference_class
            st.rerun()


def _map_picture(out: Path, s: dict, k: str, o: dict) -> bytes:
    """The map view as a picture with title, legend and source line (PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch
    from PIL import Image

    im = Image.open(out / o["png"])
    w, h = im.size
    fig, ax = plt.subplots(figsize=(9, 9 * h / w + 1.2), dpi=150)
    ax.imshow(im)
    ax.set_axis_off()
    ax.set_title(f"{s.get('title') or s.get('id')}\n{o['label']}", loc="left", fontsize=12, fontweight="bold")
    leg = o.get("legend")
    if leg and "min" in leg:
        cm = LinearSegmentedColormap.from_list("l", leg["colors"])
        sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(leg["min"], leg["max"]))
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03)
        cb.ax.tick_params(labelsize=10)
    elif leg:
        ax.legend(handles=[Patch(color=c, label=l) for l, c in leg.items()], loc="upper left",
                  bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10)
    fig.text(0.01, 0.005, f"GeoForest image analysis; Sentinel-2 L2A, {s.get('res_m', 10):g} m pixels; "
             f"processed {s.get('created', '')}. See METHODS.txt.", fontsize=7.5, color="#444")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _kmz(out: Path, s: dict, o: dict) -> bytes:
    import zipfile

    (by0, bx0), (by1, bx1) = s.get("overlay_bounds") or s["bounds"]
    kml = (f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><GroundOverlay>'
           f"<name>{o['label']}</name><Icon><href>map.png</href></Icon><LatLonBox><north>{by1}</north>"
           f"<south>{by0}</south><east>{bx1}</east><west>{bx0}</west></LatLonBox></GroundOverlay></kml>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", kml)
        z.write(out / o["png"], "map.png")
    return buf.getvalue()


def _with_methods(files: dict, methods: str) -> bytes:
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr("METHODS.txt", methods)
    return buf.getvalue()


MCA_RANGES = {"Very high": "0.8 to 1.0", "High": "0.6 to 0.8", "Moderate": "0.4 to 0.6", "Low": "0.2 to 0.4",
              "Very low": "0 to 0.2"}


def analysis_results():
    from plantmore import analysis as AN

    done = []
    for d in sorted(ANALYSIS_DIR.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            done.append((d.parent, json.loads(d.read_text())))
        except Exception:
            pass
    if not done:
        st.info("No finished analyses yet.")
        return
    names = {f"{s.get('title') or p.name}": (p, s) for p, s in done}
    pick = st.selectbox("Analysis", list(names), key="an-pick")
    out, s = names[pick]
    n = s["numbers"]
    yrs = s["years"]
    c = st.columns([1, 1.45, 1])
    c[0].metric("Area", f"{s['area_ha']:,.0f} ha", help=f"Processed at {s.get('res_m', 10):.0f} m pixels")
    c[1].metric("Years compared", " & ".join(map(str, yrs)) if len(yrs) <= 2 else ", ".join(map(str, yrs)),
                help="One cloud-free image per year; the analysis compares these years, not every year between.")
    if f"mean_ndvi_{yrs[-1]}" in n:
        first = n.get(f"mean_ndvi_{yrs[0]}")
        last = n[f"mean_ndvi_{yrs[-1]}"]
        c[2].metric(f"Mean NDVI {yrs[-1]}", f"{last:.2f}",
                    None if first is None or len(yrs) < 2 else f"{last - first:+.2f} since {yrs[0]}")

    layers = {o["label"]: (k, o) for k, o in s["outputs"].items() if o.get("png")}
    if layers:
        default = next((i for i, l in enumerate(layers) if l.startswith("Land cover")), 0)
        lay = st.selectbox("Choose a map to display", list(layers), index=default, key="an-layer",
                           help="Pick another map from the list: indices, land cover, change, multi-criteria score")
        k, o = layers[lay]
        (y0, x0), (y1, x1) = s["bounds"]
        m = folium.Map(location=[(y0 + y1) / 2, (x0 + x1) / 2], tiles=None, control_scale=True, max_zoom=19)
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery", name="Satellite basemap").add_to(m)
        if s.get("overlay_bounds"):
            (by0, bx0), (by1, bx1) = s["overlay_bounds"]
        else:                                    # older results: bounds from the GeoTIFF
            import rasterio
            from rasterio.warp import transform_bounds

            with rasterio.open(out / o["tif"]) as r:
                bx0, by0, bx1, by1 = transform_bounds(r.crs, 4326, *r.bounds)
        folium.raster_layers.ImageOverlay(png_data_url(out / o["png"]), bounds=[[by0, bx0], [by1, bx1]],
                                          name=lay, opacity=0.85).add_to(m)
        if (out / "boundary.geojson").exists():
            folium.GeoJson(str(out / "boundary.geojson"), name="Boundary",
                           style_function=lambda f: {"color": "#ffffff", "weight": 2, "fill": False}).add_to(m)
        m.fit_bounds([[y0, x0], [y1, x1]])
        st.markdown(f"<div class='pm-mapnote'><b>Showing: {lay}.</b> {AN.LAYER_INFO.get(AN.layer_kind(k), '')}</div>",
                    unsafe_allow_html=True)
        show_map(m, key=f"an-map-{out.name}-{k}", height=520)
        leg = o.get("legend")
        if leg and "min" in leg:
            grad = ", ".join(leg["colors"])
            st.markdown(f"<div style='height:12px;border-radius:6px;background:linear-gradient(to right,{grad})'></div>"
                        f"<div style='display:flex;justify-content:space-between;font-size:0.9rem;font-weight:600'>"
                        f"<span>{leg['min']}</span><span>{leg['max']}</span></div>", unsafe_allow_html=True)
        elif leg:
            st.markdown(" ".join(f"<span style='background:{c};color:{'#000' if c in ('#74c476', '#c7e9a0', '#bdb5a6', '#f0f0f0', '#d9d9c3') else '#fff'};"
                                 f"padding:3px 10px;border-radius:10px;margin-right:4px;font-size:0.9rem;font-weight:600'>{l}</span>"
                                 for l, c in leg.items()), unsafe_allow_html=True)
        # download this map view
        fmts = ["Picture (PNG)", "Google Earth (KMZ)", "GIS data (GeoTIFF)"]
        f1, f2 = st.columns([3, 2])
        fmt = f1.radio("Download this map as", fmts, horizontal=True, key=f"an-fmt-{out.name}")
        meth = AN.methods_text(s, k)
        stem = f"{out.name}_{k}"
        if fmt.startswith("Picture"):
            f2.download_button("Download map (zip with methods)",
                               _with_methods({f"{stem}.png": _map_picture(out, s, k, o)}, meth), f"{stem}_png.zip",
                               "application/zip", key=f"an-dlmap-{out.name}-{k}-png", use_container_width=True)
        elif fmt.startswith("Google"):
            f2.download_button("Download map (zip with methods)", _with_methods({f"{stem}.kmz": _kmz(out, s, o)}, meth),
                               f"{stem}_kmz.zip", "application/zip", key=f"an-dlmap-{out.name}-{k}-kmz",
                               use_container_width=True)
        elif o.get("gis_zip"):
            f2.link_button("Download map (zip with methods)", o["gis_zip"], use_container_width=True)
        elif (out / o.get("tif", "")).is_file():
            f2.download_button("Download map (zip with methods)",
                               _with_methods({o["tif"]: (out / o["tif"]).read_bytes()}, meth), f"{stem}_geotiff.zip",
                               "application/zip", key=f"an-dlmap-{out.name}-{k}-tif", use_container_width=True)
        else:
            f2.caption("The GeoTIFF is in 'Download all results' below.")

    for y in yrs:
        if f"lulc_ha_{y}" in n:
            exp_ = st.expander(f"Land cover {y}: areas and accuracy (table)")
            t = pd.DataFrame({"Class": list(n[f"lulc_ha_{y}"]), "Area (ha)": list(n[f"lulc_ha_{y}"].values())})
            t["Share (%)"] = (100 * t["Area (ha)"] / max(t["Area (ha)"].sum(), 1e-9)).round(1)
            a = n.get(f"agreement_{y}")
            if a:
                t["User's accuracy (%)"] = t["Class"].map(a["users_pct"])
                t["Producer's accuracy (%)"] = t["Class"].map(a["producers_pct"])
                tot = pd.DataFrame([{"Class": "Overall", "Area (ha)": round(t["Area (ha)"].sum(), 1),
                                     "Share (%)": 100.0, "User's accuracy (%)": a["overall_pct"],
                                     "Producer's accuracy (%)": a["overall_pct"]}])
                t = pd.concat([t, tot], ignore_index=True)
                exp_.caption(f"Accuracy columns: agreement with ESA WorldCover 2021 on {a['test_points']} held-out "
                             f"points ({a['overall_pct']}% overall, kappa {a['kappa']}). For accuracy against "
                             f"reference data, label the points under 'Accuracy assessment' below.")
            exp_.dataframe(t, hide_index=True, use_container_width=True)
    if "transition_ha" in n:
        tr = n["transition_ha"]
        exp_ = st.expander(f"Land cover change {tr['from']} to {tr['to']}: {n.get('changed_ha', 0):,} ha changed class "
                           f"(table)")
        exp_.caption(f"Read across a row: the {tr['from']} class (left) and where that land is in {tr['to']} (columns), "
                   f"in hectares. The diagonal is land that kept its class."
                   + (f" A change counts only where the class differs and NDVI changed by at least "
                      f"{n['change_rule']['ndvi_min']} beyond the site-wide shift of "
                      f"{n['change_rule']['ndvi_shift']:+.3f}." if n.get("change_rule") else ""))
        exp_.dataframe(pd.DataFrame(tr["matrix"]).T, use_container_width=True)
    if "mca_class_ha" in n:
        goal = s.get("settings", {}).get("mca_goal")
        exp_ = st.expander("Multi-criteria analysis" + (f": {goal}" if goal else "") + " (tables)")
        exp_.caption("Every pixel gets a score from 0 to 1 by combining the criteria below with their weights; 1 means "
                   "it meets the criteria best. Each criterion is first scaled from 0 to 1 within the area. The "
                   "second table shows how much of the area falls in each score class (map: 'Multi-criteria score').")
        m1, m2 = exp_.columns([2, 3])
        cr = pd.DataFrame([{"Criterion": AN.CRITERIA.get(k2, (k2,))[0],
                            "Scores higher when the value is": n.get("mca_directions", {}).get(
                                k2, AN.CRITERIA.get(k2, ("", "higher"))[1]),
                            "Weight (%)": round(100 * w)} for k2, w in n["mca_weights"].items()])
        m1.dataframe(cr, hide_index=True, use_container_width=True)
        tot_ha = sum(n["mca_class_ha"].values()) + n.get("mca_excluded_ha", 0)
        mt = pd.DataFrame([{"Suitability": c_, "Score": MCA_RANGES.get(c_, ""), "Area (ha)": v,
                            "Share of the area (%)": round(100 * v / max(tot_ha, 1e-9), 1)}
                           for c_, v in n["mca_class_ha"].items()]
                          + [{"Suitability": "Left out", "Score": "constraint: " + (", ".join(n.get("mca_excluded", []))
                                                                                  or "none"),
                              "Area (ha)": n.get("mca_excluded_ha", 0),
                              "Share of the area (%)": round(100 * n.get("mca_excluded_ha", 0) / max(tot_ha, 1e-9), 1)}])
        m2.dataframe(mt, hide_index=True, use_container_width=True)

    if "points_to_label" in s["outputs"]:
        with st.expander("Accuracy assessment: label the points", expanded=False):
            analysis_labelling(out, s)

    st.markdown("**Downloads**")
    d1, d2 = st.columns(2)
    if s.get("results_zip"):
        d1.link_button("Download all results (zip: GeoTIFFs, tables, report, methods)", s["results_zip"],
                       type="primary", use_container_width=True)
    else:
        import zipfile

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.suffix in (".tif", ".pdf", ".csv", ".kml", ".geojson", ".json"):
                    z.write(f, f.name)
            z.writestr("METHODS.txt", AN.methods_text(s))
        d1.download_button("Download all results (zip: GeoTIFFs, tables, report, methods)", buf.getvalue(),
                           f"{out.name}.zip", "application/zip", type="primary", use_container_width=True)
    if (out / "report.pdf").exists():
        d2.download_button("Report with methods (PDF)", (out / "report.pdf").read_bytes(), f"{out.name}_report.pdf",
                           "application/pdf", use_container_width=True)


def page_analysis():
    st.subheader("Image analysis")
    st.caption("Automatic processing of free satellite images (Sentinel-2, ESA WorldCover, Copernicus DEM) for any "
               "boundary: indices, land use / land cover with accuracy, change and multi-criteria analysis.")
    t1, t2, t3 = st.tabs(["Results", "New analysis", "How it works"])
    with t2:
        new_analysis_form()
    with t3:
        st.markdown("""
- **Boundary**: uploaded by the user, or taken from the World Database on Protected Areas (WDPA, UNEP-WCMC).
- **Images**: Sentinel-2 L2A, one composite per year: the median of cloud-free looks within 45 days of mid-December
  (dry season) or mid-July (rainy season). Pixel size 10 m up to 20,000 ha, 20 m up to 80,000 ha, 30 m above.
- **Indices**: NDVI (greenness), MNDWI (water), NDBI (built-up), BSI (bare soil).
- **Land use / land cover**: Random Forest (200 trees) on the six Sentinel-2 bands and four indices, trained on a
  stratified random sample of ESA WorldCover 2021 classes within the area.
- **Accuracy**: overall accuracy, kappa, user's and producer's accuracy on 30% of the sample points held out from
  training. For an accuracy assessment against reference data, label the stratified random points (50 per class)
  in the app on high-resolution imagery, blind to the map class (or in Google Earth with the KML): the app returns
  area-weighted overall accuracy with its 95% interval and user's accuracy per class (Olofsson et al. 2014).
- **Change**: land cover transition matrix (ha) and NDVI difference between the first and last year. A pixel
  changes class only where the classification differs and NDVI changed by at least 0.15 beyond the site-wide
  shift between the two years (from rainfall or image timing); elsewhere it keeps its first-year class.
- **Multi-criteria analysis**: weighted linear combination of criteria scaled 0 to 1 within the area (slope and
  elevation from the Copernicus DEM GLO-30; NDVI; distance to water and to built-up areas), with land covers chosen
  as constraints left out. Scores are grouped into five classes.
- **Processing** runs on GitHub Actions; a job takes about 2 minutes for a small site and up to about an hour for
  a large reserve.
""")
    with t1:
        analysis_results()


st.sidebar.markdown(f"<div class='pm-help'>Help: <a href='mailto:{CONTACT_EMAIL}'>{CONTACT_EMAIL}</a></div>",
                    unsafe_allow_html=True)
if SAT_ONLY:
    {"Overview": page_sat_overview, "Change analysis": page_sat_change, "Vegetation indices": page_indices,
     "Downloads": page_sat_downloads, "Image analysis": page_analysis, "Add a site": page_add_site, "About and methods": page_sat_about}[page]()
else:
    {
        "Overview": page_overview, "Map": page_map, "Change analysis": page_change, "Trees and species": page_trees,
        "Management zones": page_zones, "Planting planner": page_planner, "Vegetation indices": page_indices,
        "Downloads": page_downloads, "Image analysis": page_analysis, "Add a site": page_add_site,
        "About and methods": page_about,
    }[page]()
release_memory()
