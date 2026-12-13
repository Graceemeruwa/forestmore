"""Runs every page of the Streamlit app on the real results and checks for errors."""

import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("streamlit_folium")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
RESULTS = Path(__file__).resolve().parents[1] / "results" / "awba"
PAGES = ["Overview", "Map", "Change analysis", "Trees and young plants", "Management zones",
         "Planting planner", "Vegetation trend", "Downloads", "Add a site", "About and methods"]

pytestmark = pytest.mark.skipif(not (RESULTS / "site_boundary.geojson").exists(), reason="no results")


@pytest.fixture(scope="module")
def at():
    a = AppTest.from_file(APP, default_timeout=180)
    a.run()
    assert not a.exception, a.exception
    return a


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(at, page):
    t = time.time()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    print(f"{page}: {time.time() - t:.1f}s")


def test_overview_metrics(at):
    at.sidebar.radio[0].set_value("Overview").run()
    labels = [m.label for m in at.metric]
    # Dec 2026 has a closed canopy, so the first card counts the Nov 2022 plants still under canopy
    assert labels[:4] == ["Nov 2022 plants still under canopy", "Greenness score", "Plantable area", "Seedlings needed"]
    assert not any(l.startswith("Green cover") for l in labels)


def test_cards_follow_selected_flight(at):
    at.sidebar.radio[0].set_value("Overview").run()
    first = [m.value for m in at.metric][:4]
    at.sidebar.selectbox(key="fa").set_value("2022-11").run()
    labels = [m.label for m in at.metric]
    values = [m.value for m in at.metric][:4]
    assert labels[0] == "Trees and young plants" and values[0] != first[0] and values[2] != first[2]
    assert any("Showing Nov 2022" in m.value for m in at.markdown)
    at.sidebar.selectbox(key="fa").set_value("2026-12").run()   # shared app: put the default back


def test_slide_compare_view(at):
    at.sidebar.radio[0].set_value("Overview").run()
    seg = [w for w in at.get("button_group") if w.key == "view-Overview"][0]
    assert seg.options[0] == "Slide to compare"
    seg.set_value("Slide to compare").run()
    assert not at.exception, [e.value for e in at.exception]
    plant = [m for m in at.metric if m.label == "Plantable area"][0].value
    assert plant.endswith("ha") and float(plant.split()[0]) > 0


def test_only_same_season_flights_shown(at):
    """Awba is set to compare Nov 2022 with Dec 2026 only (sites/awba/site.yaml 'flights')."""
    at.sidebar.radio[0].set_value("Change analysis").run()
    fa = at.sidebar.selectbox(key="fa")
    fb = at.sidebar.selectbox(key="fb")
    assert list(fa.options) == ["Dec 2026 (dry season)", "Nov 2022 (dry season)"][::-1]
    assert fa.value == "2026-12" and fb.value == "2022-11"
    assert not any("different seasons" in w.value for w in at.warning)


def test_planner_numbers_follow_spacing(at):
    at.sidebar.radio[0].set_value("Planting planner").run()
    assert not at.slider, "planner should have no sliders"
    per_ha = [m for m in at.metric if m.label == "Seedlings per ha"][0].value
    assert per_ha == "1,111"
    a = float([m for m in at.metric if m.label == "Plantable area"][0].value.split()[0])
    sp = [s for s in at.selectbox if s.label == "Spacing"][0]
    sp.set_value(4.0).run()
    assert [m for m in at.metric if m.label == "Seedlings per ha"][0].value == "625"
    b = float([m for m in at.metric if m.label == "Plantable area"][0].value.split()[0])
    assert b < a          # wider spacing keeps new planting further from existing plants
    sp.set_value(3.0).run()


def test_trees_page_table_has_coordinates(at):
    at.sidebar.radio[0].set_value("Trees and young plants").run()
    labels = [m.label for m in at.metric]
    # Dec 2026: closed canopy, so plants of Nov 2022 under canopy and minimum detections
    assert labels[:4] == ["Nov 2022 plants under canopy", "Larger crowns detected (minimum)",
                          "Separate young plants (minimum)", "Green cover of land"]
    assert any("canopy has closed" in i.value for i in at.info)
    at.selectbox[0].set_value("2022-11").run()
    labels = [m.label for m in at.metric]
    assert labels[:4] == ["Larger trees", "Young trees and seedlings", "Total", "Per hectare of land"]
    df = at.dataframe[0].value
    assert {"Type", "Latitude", "Longitude", "Crown across, east-west (m)", "Confidence"} <= set(df.columns)
    if len(df):
        assert df["Latitude"].between(7.43, 7.45).all() and df["Longitude"].between(3.88, 3.90).all()


def test_no_sliders_anywhere(at):
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.slider and not at.sidebar.slider, page


def test_overview_change_view_runs(at):
    at.sidebar.radio[0].set_value("Overview").run()
    at.session_state["view-Overview"] = "Change map"
    at.run()
    assert not at.exception
    assert [m.label for m in at.metric][-3:] == ["Became green", "Lost green cover", "Net change"]
    at.session_state["view-Overview"] = None
    at.run()


def test_add_site_form_validates(at):
    at.sidebar.radio[0].set_value("Add a site").run()
    at.text_input[0].set_value("Test plot")
    at.text_input[1].set_value("https://example.com/not-drive")
    at.button[0].click().run()
    assert any("check the details" in e.value for e in at.error)
    at.text_input[1].set_value("https://drive.google.com/drive/folders/1WcmgbjRqn4mLZYa-nXBeHsW85cRUCqN-")
    at.button[0].click().run()
    assert not at.error
    assert any("Upload files" in m.value for m in at.markdown)   # no token in tests: download route shown


def test_about_lists_references(at):
    at.sidebar.radio[0].set_value("About and methods").run()
    text = " ".join(m.value for m in at.markdown)
    for doi in ("10.13031/2013.27838", "10.1111/2041-210X.13472", "10.1016/j.rse.2014.02.015"):
        assert doi in text


def test_zones_marked_temporary(at):
    at.sidebar.radio[0].set_value("Management zones").run()
    assert any("not the department's zones" in i.value for i in at.info)


def test_satellite_seasonal_table(at):
    at.sidebar.radio[0].set_value("Vegetation trend").run()
    if not (RESULTS / "s2_ndvi.csv").exists():
        pytest.skip("no satellite series")
    cmp = at.dataframe[0].value
    assert "Satellite NDVI (within 45 days)" in cmp.columns and len(cmp) >= 1


def test_stale_helper_modules_are_reloaded():
    """Streamlit Cloud keeps src/ modules in memory across a redeploy. Simulate an old
    plantmore.site without the newer functions and check the app reloads it."""
    import sys
    import types

    import plantmore.site as real_site

    at0 = AppTest.from_file(APP, default_timeout=180)
    at0.run()
    assert not at0.exception
    stale = types.ModuleType("plantmore.site")
    for name in dir(real_site):
        if name not in ("combine_plants", "disks", "near_points"):
            setattr(stale, name, getattr(real_site, name))
    saved = {m: mod for m, mod in sys.modules.items() if m == "plantmore" or m.startswith("plantmore.")}
    saved_stamp = sys._plantmore_stamp
    try:
        sys.modules["plantmore.site"] = stale
        sys._plantmore_stamp = ("pretend-old-version",)
        at1 = AppTest.from_file(APP, default_timeout=180)
        at1.run()
        assert not at1.exception, [e.value for e in at1.exception]
        assert hasattr(sys.modules["plantmore.site"], "combine_plants")
    finally:
        for m in [m for m in sys.modules if m == "plantmore" or m.startswith("plantmore.")]:
            del sys.modules[m]
        sys.modules.update(saved)
        sys._plantmore_stamp = saved_stamp


def test_ndvi_maps_and_change(at):
    at.sidebar.radio[0].set_value("Vegetation trend").run()
    labels = [m.label for m in at.metric]
    assert any(l.startswith("Mean NDVI, Nov 2022") for l in labels), labels
    seg = [w for w in at.get("button_group") if w.key == "ndvi-view"][0]
    seg.set_value("NDVI change").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Mean NDVI change" in [m.label for m in at.metric]


def test_trees_page_meta_baseline(at):
    at.sidebar.radio[0].set_value("Trees and young plants").run()
    assert any("2020" in w.value and "before the 2022" in w.value for w in at.warning)
    labels = [m.label for m in at.metric]
    assert "Tall tree tops (5 m and over)" in labels and "Larger trees already there" in labels
    cols = list(at.dataframe[0].value.columns)
    assert "Height before planting, 2020 (m)" in cols


def test_downloads_build_pdf_and_zip(at):
    import io
    import zipfile

    at.sidebar.radio[0].set_value("Downloads").run()
    [b for b in at.button if b.key == "mk-pdf"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    pdf = at.session_state["pdf"]
    assert pdf.startswith(b"%PDF")
    pdfium = pytest.importorskip("pypdfium2")
    assert len(pdfium.PdfDocument(pdf)) == 2
    [b for b in at.button if b.key == "mk-zip"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    names = zipfile.ZipFile(io.BytesIO(at.session_state["zip"])).namelist()
    for n in ("README.txt", "plantable.tif", "water.tif", "boundary.geojson", "zones.csv", "ndvi_2022-11.tif",
              "before_planting_2020_meta_chm.tif"):
        assert n in names, names
    assert any(n.startswith("plants_") and n.endswith(".geojson") for n in names)
    (Path("/tmp") / "bulletin_test.pdf").write_bytes(pdf)


def test_new_results_clear_cached_data(monkeypatch):
    """A new flight or changed site settings must not be hidden by data cached before they arrived."""
    import streamlit as st

    a = AppTest.from_file(APP, default_timeout=180)
    a.run()
    cleared = []
    monkeypatch.setattr(st.cache_resource, "clear", lambda: cleared.append(1))
    marker = Path(APP).parents[1] / "sites" / "awba" / "_test_marker.txt"
    try:
        a.run()
        assert not cleared, "nothing changed, so nothing should be cleared"
        marker.write_text("new")
        a.run()
        assert cleared, "changed site files should clear the cache"
    finally:
        marker.unlink(missing_ok=True)
