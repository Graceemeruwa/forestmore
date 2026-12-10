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

from plantmore import planner, render  # noqa: E402
from plantmore import site as S  # noqa: E402
from plantmore.aoi import load_boundary  # noqa: E402

RESULTS = ROOT / "results"
DEFAULT_SITE = "awba"
SITE_NAMES = {"awba": "Awba Dam replanting site, University of Ibadan"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NICE = {"zone": "Zone", "area_ha": "Area (ha)", "mapped_ha": "Mapped (ha)", "water_ha": "Water (ha)",
        "land_ha": "Land (ha)", "green_cover_pct": "Green cover (%)", "plantable_ha": "Plantable (ha)",
        "seedlings": "Seedlings", "trees": "Trees", "trees_per_ha": "Trees per ha", "flight": "Flight",
        "season": "Season", "green_cover_ha": "Green cover (ha)", "green_cover_pct_of_land": "Green cover (% of land)",
        "exg_median": "Greenness score"}
PAGES = ["Overview", "Map", "Change analysis", "Number of trees", "Management zones",
         "Planting planner", "Satellite trend", "About and methods"]

st.set_page_config(page_title="PlantMore", page_icon="🌱", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 3.2rem;}
div[data-testid="stMetric"] {background: #f3f8f2; border: 1px solid #dbe9d8; border-radius: 10px; padding: 10px 14px;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #35563a;}
.pm-title {font-size: 1.7rem; font-weight: 700; color: #1f5130; margin-bottom: 0;}
.pm-sub {color: #5d6f60; margin-top: 0;}
.pm-logo {font-size: 1.5rem; font-weight: 800; color: #1f5130;}
</style>""", unsafe_allow_html=True)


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
    fg = folium.FeatureGroup(name=f"Detected trees ({len(trees):,})", show=show)
    t = trees.nlargest(limit, "score") if len(trees) > limit else trees
    for r in t.itertuples():
        folium.Circle([r.lat, r.lon], radius=max(0.3, (r.crown_w_m + r.crown_h_m) / 4), weight=1.5,
                      color="#ffe600", fill=True, fill_opacity=0.25,
                      tooltip=f"score {r.score:.2f}, crown {r.crown_w_m:.1f} m").add_to(fg)
    fg.add_to(m)


def show_map(m, key, height=520):
    folium.LayerControl(collapsed=False).add_to(m)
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
    st.markdown('<div class="pm-logo">🌱 PlantMore</div>', unsafe_allow_html=True)
    st.caption("Drone-based plantation monitoring")
    sites = sorted(p.name for p in RESULTS.iterdir() if (p / "site_boundary.geojson").exists()) if RESULTS.exists() else []
    if not sites:
        st.error("No processed sites found in results/.")
        st.stop()
    site_key = st.selectbox("Select plantation", sites, index=sites.index(DEFAULT_SITE) if DEFAULT_SITE in sites else 0,
                            format_func=lambda k: SITE_NAMES.get(k, k))
    page = st.radio("Menu", PAGES, label_visibility="collapsed")
    with st.expander("Upload a site boundary"):
        up = st.file_uploader("Shapefile (.zip), KML/KMZ, GeoJSON or GeoPackage",
                              type=["zip", "kml", "kmz", "geojson", "json", "gpkg"])
        st.caption("Leave empty to use the area covered by every drone flight.")

boundary_bytes, boundary_name = (up.getvalue(), up.name) if up is not None else (None, None)
try:
    site = get_site(site_key, boundary_bytes, boundary_name)
except Exception as e:  # bad upload or no overlap
    st.error(f"Could not use that boundary: {e}")
    st.stop()

if not site.inside.any() or all(not np.isfinite(site.cover[f]).any() for f in site.flights):
    st.error("The uploaded boundary does not overlap any drone flight.")
    st.stop()

flights = site.flights
dry_flight, has_dry = S.pick_dry_flight(flights)
with st.sidebar:
    st.markdown("**Select years**")
    flight_a = st.selectbox("Flight", flights, index=len(flights) - 1, format_func=label, key="fa")
    flight_b = st.selectbox("Compare with", flights, index=0, format_func=label, key="fb")
    min_score = st.slider("Tree detection confidence", 0.1, 0.9, 0.3, 0.05,
                          help="Higher = fewer, more certain trees.")
    if up is not None:
        st.success("Using uploaded boundary")

boundary_gdf = site_boundary_gdf(site)
summ_a = S.site_summary(site, flight_a)

st.markdown('<div class="pm-title">Plantation Monitoring Made Easy</div>', unsafe_allow_html=True)
st.markdown(f'<p class="pm-sub">{SITE_NAMES.get(site_key, site_key)} · {summ_a["boundary_ha"]} ha · '
            f'{len(flights)} drone flights</p>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=12)
def _plantable(key: tuple, _site, dry: str, open_max, buffer_m, min_patch):
    out = S.plantable_area(_site.cover[dry], _site.water, _site.inside, _site.grid.res,
                           open_max_pct=open_max, water_buffer_m=buffer_m, min_patch_m2=min_patch)
    release_memory()
    return out


def plantable_now(open_max=30, buffer_m=15, min_patch=100):
    return _plantable((site_key, boundary_name, dry_flight, open_max, buffer_m, min_patch), site, dry_flight,
                      open_max, buffer_m, min_patch)


def plantable_overlay(open_max=30, buffer_m=15):
    return overlay("plantable", (site_key, boundary_name, dry_flight, open_max, buffer_m), site,
                   plantable_now(open_max, buffer_m))


def tree_count_for(flight):
    t = get_trees(site_key, flight)
    if t is None:
        return None
    return trees_inside(t, site, min_score)


# ------------------------------------------------------------------ pages

def kpis():
    plant = plantable_now()
    plant_ha = float(plant.sum() * site.grid.cell_ha)
    seedlings = planner.seedlings_needed(plant_ha, 3.0, "square", 0.15)["total"]
    tc = tree_count_for(dry_flight)
    c = st.columns(5)
    c[0].metric("Tree count", "pending" if tc is None else f"{len(tc):,}",
                help=f"Trees and shrubs detected in the {label(dry_flight)} flight at confidence ≥ {min_score}. "
                     "Uncalibrated estimate.")
    c[1].metric("Greenness score", f"{summ_a['exg_median']:.2f}" if summ_a["exg_median"] is not None else "-",
                help="Median Excess Green index of land in the selected flight. RGB greenness, not NDVI.")
    c[2].metric("Green cover", f"{summ_a['green_cover_pct_of_land']}%",
                help="Share of land (water excluded) covered by green vegetation in the selected flight.")
    c[3].metric("Plantable area", f"{plant_ha:.1f} ha", help=f"Open ground in the {label(dry_flight)} flight.")
    c[4].metric("Seedlings needed", f"{seedlings:,}", help="At 3 x 3 m spacing plus 15% for replacements.")


def map_tabs():
    t1, t2, t3 = st.tabs([label(flight_a), label(flight_b), "Change map"])
    for tab, f, key in ((t1, flight_a, "ma"), (t2, flight_b, "mb")):
        with tab:
            m = base_map(site)
            add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), "Drone image")
            add_overlay(m, overlay("cover", (f, site_key, boundary_name), site), "Green cover", show=False, opacity=0.8)
            add_overlay(m, overlay("water", (site_key, boundary_name), site), "Water", show=False)
            tc = tree_count_for(f)
            if tc is not None:
                add_trees(m, tc, show=False)
            add_boundary(m, boundary_gdf)
            show_map(m, key=f"{key}-{page}")
    with t3:
        change_block(key=f"mc-{page}")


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
    plant = plantable_now()
    m = base_map(site, 640)
    add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), f"Drone image {label(f)}")
    add_overlay(m, overlay("cover", (f, site_key, boundary_name), site), "Green cover", show=False, opacity=0.8)
    add_overlay(m, overlay("water", (site_key, boundary_name), site), "Water", show=False)
    add_overlay(m, plantable_overlay(), "Plantable ground", show=False)
    tc = tree_count_for(f)
    if tc is not None:
        add_trees(m, tc, show=False)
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
    st.subheader("Number of trees")
    f = st.selectbox("Flight for tree count", flights, index=flights.index(dry_flight), format_func=label)
    t = tree_count_for(f)
    if t is None:
        st.info("Tree detection has not run for this flight yet.")
        return
    if S.season(f) == "wet":
        st.warning("Wet-season flight: green undergrowth looks like tree crowns, so this count is not reliable. "
                   "Use a dry-season flight for tree counts.")
    land_ha = S.site_summary(site, f)["land_ha"]
    c = st.columns(4)
    c[0].metric("Trees detected", f"{len(t):,}")
    c[1].metric("Trees per ha (land)", f"{len(t) / land_ha:.0f}" if land_ha else "-")
    c[2].metric("Median crown width", f"{t['crown_w_m'].median():.1f} m" if len(t) else "-")
    c[3].metric("Confidence threshold", f"{min_score:.2f}")
    m = base_map(site, 560)
    add_overlay(m, get_rgb_overlay(site_key, f, site, f"{site_key}-{f}-{boundary_name}"), "Drone image")
    add_trees(m, t, show=True)
    add_boundary(m, boundary_gdf)
    show_map(m, key="trees-map", height=560)
    if len(t):
        fig = px.histogram(t, x="crown_w_m", nbins=30, title="Crown width",
                           labels={"crown_w_m": "Crown width (m)"})
        fig.update_traces(marker_color="#2e8b57")
        fig.update_yaxes(title_text="Number of trees")
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("Download tree list (CSV)", t.to_csv(index=False), f"trees_{site_key}_{f}.csv", "text/csv")
    st.caption("Detected with DeepForest (pre-trained tree crown model) on 10 cm imagery. Counts are uncalibrated "
               "until checked against hand-counted plots; very small seedlings are often missed.")


def page_zones():
    st.subheader("Management zones")
    c = st.columns([1, 2])
    size = c[0].select_slider("Block size", options=[50, 100, 200], value=100, format_func=lambda v: f"{v} m")
    zf = c[1].file_uploader("Or upload a zone map (zipped shapefile, GeoJSON, KML)", type=["zip", "geojson", "json", "kml", "gpkg"])
    zones = zones_for(site, size, zf)
    zid = S.zone_raster(zones, site.grid)
    plant = plantable_now()
    t = get_trees(site_key, dry_flight)
    txy = trees_inside(t, site, min_score)[["x", "y"]].to_numpy() if t is not None else None
    tab = S.zone_table(zones, zid, site.grid, site.cover[flight_a], site.water, plant,
                       planner.seedlings_per_ha(3.0), 0.15, trees_xy=txy)
    m = base_map(site, 480)
    add_overlay(m, get_rgb_overlay(site_key, flight_a, site, f"{site_key}-{flight_a}-{boundary_name}"), "Drone image")
    add_overlay(m, plantable_overlay(), "Plantable ground", show=False)
    add_boundary(m, boundary_gdf, zones=zones)
    show_map(m, key="zones-map", height=480)
    st.dataframe(tab.rename(columns=NICE), hide_index=True, use_container_width=True)
    st.caption(f"Green cover from {label(flight_a)}; plantable ground and trees from {label(dry_flight)}; "
               "seedlings at 3 x 3 m plus 15%. Change spacing in the Planting planner.")
    st.download_button("Download zone table (CSV)", tab.rename(columns=NICE).to_csv(index=False), f"zones_{site_key}.csv", "text/csv")


def page_planner():
    st.subheader("Planting planner")
    if not has_dry:
        st.warning("No dry-season flight yet: grass is green in the wet season, so open ground is underestimated.")
    c = st.columns(4)
    species = c[0].text_input("Species", "Species to plant")
    spacing = c[1].number_input("Spacing (m)", 1.0, 10.0, 3.0, 0.5)
    layout = c[2].selectbox("Layout", ["square", "triangular"])
    allowance = c[3].slider("Extra for replacements", 0, 30, 15, 1, format="%d%%") / 100
    c2 = st.columns(3)
    open_max = c2[0].slider("Open ground = green below", 10, 60, 30, 5, format="%d%%",
                            help="A 0.5 m cell is open ground when less than this share of it is green.")
    buffer_m = c2[1].slider("Keep away from water (m)", 0, 50, 15, 5)
    size = c2[2].select_slider("Zone block size", options=[50, 100, 200], value=100, format_func=lambda v: f"{v} m")
    plant = plantable_now(open_max, buffer_m)
    plant_ha = float(plant.sum() * site.grid.cell_ha)
    need = planner.seedlings_needed(plant_ha, spacing, layout, allowance)
    k = st.columns(4)
    k[0].metric("Plantable area", f"{plant_ha:.2f} ha")
    k[1].metric("Seedlings per ha", f"{need['per_ha']:,}")
    k[2].metric("Seedlings to plant", f"{need['base']:,}")
    k[3].metric("Total incl. replacements", f"{need['total']:,}")
    zones = S.grid_zones(boundary_gdf, size_m=size)
    zid = S.zone_raster(zones, site.grid)
    tab = S.zone_table(zones, zid, site.grid, site.cover[dry_flight], site.water, plant,
                       planner.seedlings_per_ha(spacing, layout), allowance)
    tab = tab[tab["plantable_ha"] > 0][["zone", "plantable_ha", "seedlings"]].rename(columns=NICE)
    m = base_map(site, 460)
    add_overlay(m, get_rgb_overlay(site_key, dry_flight, site, f"{site_key}-{dry_flight}-{boundary_name}"), "Drone image")
    add_overlay(m, plantable_overlay(open_max, buffer_m), "Plantable ground")
    add_boundary(m, boundary_gdf, zones=zones)
    show_map(m, key="planner-map", height=460)
    st.dataframe(tab, hide_index=True, use_container_width=True)
    st.download_button("Download planting plan (CSV)", tab.assign(Species=species, **{"Spacing (m)": spacing}, Layout=layout)
                       .to_csv(index=False), f"planting_plan_{site_key}.csv", "text/csv")
    st.caption(f"Plantable = open ground in the {label(dry_flight)} flight, at least {buffer_m} m from water, "
               "patches of 100 m² or more. Roads, paths and recently planted rows are not separated yet: "
               "check on the map before ordering seedlings.")


def page_satellite():
    st.subheader("Satellite trend (Sentinel-2)")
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
    c = st.columns(3)
    c[0].metric("Clear scenes", f"{len(df):,}")
    c[1].metric("Latest", f"{df['ndvi'].iloc[-1]:.2f}", help=str(df["date"].iloc[-1]))
    c[2].metric("Period", f"{df['date'].iloc[0][:4]}-{df['date'].iloc[-1][:4]}")
    st.caption("Mean NDVI of clear land inside the site boundary (10 m pixels; clouds, shadow and water removed; "
               f"scenes below NDVI {0.05} dropped as likely haze). "
               "Dotted lines mark drone flights. This shows the whole site's greening and drying, not individual trees.")


def page_about():
    st.subheader("About and methods")
    st.markdown("""
**What the app shows**

- **Green cover**: share of land covered by any green vegetation (trees, shrubs, grass), from the drone images
  at 10 cm. Water is excluded. A pixel is green when its Excess Green index (2G - R - B over R + G + B) is above 0.05.
- **Greenness score**: median Excess Green of the land. It is a relative score from an ordinary colour camera,
  not NDVI, which needs a near-infrared camera.
- **Water**: grey, smooth, unsaturated areas found in at least half of the flights.
- **Tree count**: tree and shrub crowns detected with DeepForest, a pre-trained deep-learning crown detector,
  on 10 cm images. Reliable in dry-season flights; uncalibrated until checked against hand counts.
- **Change**: 0.5 m cells that became green or lost green cover between two flights. Compare flights from the
  same season; otherwise rainfall dominates.
- **Plantable ground**: open ground in a dry-season flight (when grass is brown), away from water. Roads, paths
  and buildings inside the boundary are not separated yet.
- **Seedlings**: square spacing s gives 10,000 / s² per hectare (3 x 3 m = 1,111); triangular gives
  10,000 / (0.866 x s²); plus an allowance for replacing seedlings that die.
- **Satellite trend**: Sentinel-2 NDVI (10 m), updated weekly, for the period between drone flights.

**Data**: drone orthomosaics (RGB, 2-4 cm) from the project's Google Drive folder, processed automatically
when a new flight is added. Sentinel-2 Level-2A from Microsoft Planetary Computer.

**Credit**: app design and approach adapted from ForestSight.
""")
    rows = [site.summaries[f] for f in flights]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


{
    "Overview": page_overview, "Map": page_map, "Change analysis": page_change, "Number of trees": page_trees,
    "Management zones": page_zones, "Planting planner": page_planner, "Satellite trend": page_satellite,
    "About and methods": page_about,
}[page]()
release_memory()
