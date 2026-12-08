"""Runs every page of the Streamlit app on the real results and checks for errors."""

import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("streamlit_folium")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
RESULTS = Path(__file__).resolve().parents[1] / "results" / "awba"
PAGES = ["Overview", "Map", "Change analysis", "Number of trees", "Management zones",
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
    assert labels[:5] == ["Tree count", "Greenness score", "Green cover", "Plantable area", "Seedlings needed"]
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
