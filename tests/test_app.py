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
         "Planting planner", "Satellite trend", "About and methods"]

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
    assert labels[:6] == ["Trees and young plants", "Green cover, dry season", "Green cover, wet season",
                          "Greenness score", "Plantable area", "Seedlings needed"]
    dry = [m for m in at.metric if m.label == "Green cover, dry season"][0].value
    wet = [m for m in at.metric if m.label == "Green cover, wet season"][0].value
    assert float(dry.rstrip("%")) < float(wet.rstrip("%"))
    plant = [m for m in at.metric if m.label == "Plantable area"][0].value
    assert plant.endswith("ha") and float(plant.split()[0]) > 0


def test_change_season_warning(at):
    at.sidebar.radio[0].set_value("Change analysis").run()
    fa = at.sidebar.selectbox(key="fa")
    fb = at.sidebar.selectbox(key="fb")
    fa.set_value("2022-11").run()
    fb.set_value("2022-05").run()
    assert any("different seasons" in w.value for w in at.warning)
    fb.set_value("2022-02").run()
    assert not any("different seasons" in w.value for w in at.warning)


def test_planner_numbers_follow_spacing(at):
    at.sidebar.radio[0].set_value("Planting planner").run()
    per_ha = [m for m in at.metric if m.label == "Seedlings per ha"][0].value
    assert per_ha == "1,111"
    at.number_input[0].set_value(4.0).run()
    assert [m for m in at.metric if m.label == "Seedlings per ha"][0].value == "625"


def test_trees_page_table_has_coordinates(at):
    at.sidebar.radio[0].set_value("Trees and young plants").run()
    labels = [m.label for m in at.metric]
    assert labels[:4] == ["Larger trees", "Young trees and seedlings", "Total", "Per hectare of land"]
    df = at.dataframe[0].value
    assert {"Type", "Latitude", "Longitude", "Crown across, east-west (m)", "Confidence"} <= set(df.columns)
    if len(df):
        assert df["Latitude"].between(7.43, 7.45).all() and df["Longitude"].between(3.88, 3.90).all()


def test_planner_gap_reduces_plantable(at):
    at.sidebar.radio[0].set_value("Planting planner").run()
    gap = [s for s in at.slider if s.label == "Keep away from existing plants (m)"][0]
    gap.set_value(0.0).run()
    a = float([m for m in at.metric if m.label == "Plantable area"][0].value.split()[0])
    gap.set_value(3.0).run()
    b = float([m for m in at.metric if m.label == "Plantable area"][0].value.split()[0])
    assert b < a


def test_zones_marked_temporary(at):
    at.sidebar.radio[0].set_value("Management zones").run()
    assert any("not the department's zones" in i.value for i in at.info)


def test_satellite_seasonal_table(at):
    at.sidebar.radio[0].set_value("Satellite trend").run()
    if not (RESULTS / "s2_ndvi.csv").exists():
        pytest.skip("no satellite series")
    cmp = at.dataframe[0].value
    assert "Satellite NDVI (within 45 days)" in cmp.columns and len(cmp) >= 1
