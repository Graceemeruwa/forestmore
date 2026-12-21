"""Runs every page of the Streamlit app on the real results and checks for errors."""

import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("streamlit_folium")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
RESULTS = Path(__file__).resolve().parents[1] / "results" / "awba"
PAGES = ["Overview", "Map", "Vegetation indices", "Change analysis", "Trees and species", "Management zones",
         "Planting planner", "Downloads", "Add a site", "About and methods"]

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
    # Dec 2026: closed canopy, so the Nov 2022 plants still under canopy are carried forward; NDVI from satellite
    assert labels[:4] == ["Trees and young plants", "Satellite NDVI", "Plantable area", "Seedlings needed"]
    total = int(at.metric[0].value.replace(",", ""))
    carried, seen = [int(x.split()[0].replace(",", "")) for x in at.metric[0].delta.split(" + ")]
    assert total == carried + seen and carried > 10_000
    assert labels[4] == "Green cover"   # drone green cover card (greenness score is in About)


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


def test_no_sliders_anywhere(at):
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.slider and not at.sidebar.slider, page


def test_overview_has_no_change_map(at):
    at.sidebar.radio[0].set_value("Overview").run()
    seg = [w for w in at.get("button_group") if w.key == "view-Overview"][0]
    assert "Change map" not in seg.options     # all change maps are on the Change analysis page


def test_add_site_form_validates(at):
    at.secrets["upload_password"] = "test"
    at.session_state["can_add"] = True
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
    at.sidebar.radio[0].set_value("Vegetation indices").run()
    if not (RESULTS / "s2_ndvi.csv").exists():
        pytest.skip("no satellite series")
    assert not at.exception
    # no clear-scene or monthly-median series on the page (kept in the methods)
    assert not any("Clear scene" in str(c.proto) or "Monthly median" in str(c.proto) for c in at.get("plotly_chart"))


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
    at.sidebar.radio[0].set_value("Vegetation indices").run()
    labels = [m.label for m in at.metric]
    # every dry season from 2022 to 2026: two drone flight months and three satellite-only Decembers
    assert labels[:5] == ["NDVI Nov 2022", "NDVI Dec 2023", "NDVI Dec 2024", "NDVI Dec 2025", "NDVI Dec 2026"], labels
    seg = [w for w in at.get("button_group") if w.key == "ndvi-view-indices"][0]
    assert not any(o.startswith("Change") for o in seg.options)   # changes live on the Change analysis page
    assert list(at.dataframe[0].value["Dry season"]) == ["Nov 2022", "Dec 2023", "Dec 2024", "Dec 2025", "Dec 2026"]


def test_change_page_three_rows(at):
    at.sidebar.radio[0].set_value("Change analysis").run()
    assert not at.exception, [e.value for e in at.exception]
    seg = [w for w in at.get("button_group") if w.key == "change-view"][0]
    assert seg.options[0] == "Vegetation Nov 2022 to Dec 2026 (drone)"
    assert "NDVI Nov 2022 to Dec 2026" in seg.options and "Vegetation Nov 2022 to Dec 2024 (satellite)" in seg.options
    assert not any("slider" in str(e.proto).lower() for e in at.get("iframe"))
    seg.set_value("NDVI Nov 2022 to Dec 2026").run()
    assert not at.exception and "Greener" in [m.label for m in at.metric]
    seg.set_value("Vegetation Nov 2022 to Dec 2024 (satellite)").run()
    assert not at.exception and "New vegetation" in [m.label for m in at.metric]
    seg.set_value("Vegetation Nov 2022 to Dec 2026 (drone)").run()
    labels = [m.label for m in at.metric]
    assert labels[:3] == ["Vegetation Nov 2022", "Vegetation Dec 2024", "Vegetation Dec 2026"]
    assert labels[3:5] == ["New vegetation", "Lost vegetation"]   # Random Forest maps: post-classification change
    df = at.dataframe[0].value
    assert list(df["Year"]) == ["Nov 2022", "Dec 2024", "Dec 2026"]
    assert list(df["Source"]) == ["Drone", "Satellite", "Drone"]
    v = list(df["Vegetation (ha)"])
    assert v[0] < v[1] < v[2]
    w = list(df["Water (ha, satellite)"])
    assert w[0] > w[2] > 0
    assert not any("reenness" in l for l in labels)


def test_trees_and_species_page(at):
    at.sidebar.radio[0].set_value("Trees and species").run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert labels[:4] == ["Tree crowns 2 m+", "New since 2020", "Median height (new)", "Tallest"]
    sp = at.dataframe[0].value
    assert "Terminalia ivorensis" in set(sp["Species"]) and "Estimated crowns" in sp.columns


def test_map_page_switches_flight(at):
    at.sidebar.radio[0].set_value("Map").run()
    seg = [w for w in at.get("button_group") if w.key == "map-flight"][0]
    assert list(seg.options) == ["Dec 2026 (dry season)", "Nov 2022 (dry season)"]
    seg.set_value("Nov 2022 (dry season)").run()
    assert not at.exception, [e.value for e in at.exception]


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
    for n in ("README.txt", "plantable.tif", "boundary.geojson", "zones.csv", "ndvi_2022-11.tif",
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


def test_cards_follow_map_view(at):
    at.sidebar.radio[0].set_value("Overview").run()
    seg = [w for w in at.get("button_group") if w.key == "view-Overview"][0]
    seg.set_value("Nov 2022 (dry season)").run()
    labels = [m.label for m in at.metric]
    values = [m.value for m in at.metric]
    assert labels[0] == "Trees and young plants" and values[0] == "10,302"
    assert values[1] == "0.57" and values[2] == "4.8 ha"
    seg = [w for w in at.get("button_group") if w.key == "view-Overview"][0]
    seg.set_value("Dec 2026 (dry season)").run()
    assert at.metric[0].label == "Trees and young plants" and 0.6 <= float(at.metric[1].value) <= 0.8 and at.metric[2].value == "0.8 ha"
    seg = [w for w in at.get("button_group") if w.key == "view-Overview"][0]
    seg.set_value("Slide to compare").run()


def test_add_site_has_three_options(at):
    at.secrets["upload_password"] = "test"
    at.session_state["can_add"] = True
    at.sidebar.radio[0].set_value("Add a site").run()
    r = [w for w in at.radio if w.key == "add-source"][0]
    assert r.options == ["Drone images only", "Satellite only (boundary, no drone images)", "Drone and satellite"]
    r.set_value("Satellite only (boundary, no drone images)").run()
    assert not at.exception
    labels = [w.label for w in at.text_input]
    assert "Site name" in labels and not any("drone images" in x for x in labels)


def _satellite_only_results(root):
    """A satellite-only site built from the Awba satellite maps (no drone flights)."""
    import json
    import shutil

    d = root / "river-test"
    d.mkdir()
    shutil.copy(RESULTS / "site_boundary.geojson", d / "site_boundary.geojson")
    (d / "site.json").write_text(json.dumps({"title": "River test reserve", "sources": "satellite"}))
    for f in sorted(RESULTS.glob("*/s2_ndvi.tif")) + sorted(RESULTS.glob("satellite/*/s2_ndvi.tif")):
        dest = d / "satellite" / (f.parent.name[:4] + "-12")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest / "s2_ndvi.tif")
        if f.with_suffix(".json").exists():
            shutil.copy(f.with_suffix(".json"), dest / "s2_ndvi.json")


def test_satellite_only_site(tmp_path, monkeypatch):
    _satellite_only_results(tmp_path)
    monkeypatch.setenv("GEOFOREST_RESULTS", str(tmp_path))   # restored after this test
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.radio[0].options == ["Overview", "Vegetation indices", "Change analysis", "Downloads",
                                           "Image analysis", "Add a site", "About and methods"]
    labels = [m.label for m in at.metric]
    assert labels[:4] == ["Satellite NDVI Dec 2026", "Dense vegetation Dec 2026", "Moderate vegetation Dec 2026",
                          "Water Dec 2026"], labels
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
    at.sidebar.radio[0].set_value("Change analysis").run()
    df = at.dataframe[0].value
    assert list(df["Dry season"]) == ["Dec 2022", "Dec 2023", "Dec 2024", "Dec 2025", "Dec 2026"]
    assert "Mean NDVI" in df and not any("Vegetation (ha)" == c for c in df.columns)


def test_map_has_no_height_model_layer_and_water_follows_flight():
    src = Path(APP).read_text()
    assert "add_tree_tops(m" not in src                       # crowns from the height model are not a map layer
    assert 'f"Water {short(f)}"' in src and "water_by_flight[f]" in src


def _unused_labelling_page(at):
    at.sidebar.radio[0].set_value("Accuracy labelling").run()
    assert not at.exception, [e.value for e in at.exception]
    first = [b for b in at.button if b.label == "Vegetation"][0]
    first.click().run()
    assert not at.exception
    assert len(at.session_state["acc_labels"]) == 1
    assert "1 of 300 points labelled" in [b.label for b in at.get("download_button")][0]
    # the map's own class is never shown on the page
    assert "map_class" not in str([m.value for m in at.markdown])


def test_github_settings_formats_and_errors():
    import ast
    import types

    src = Path(APP).read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and
            getattr(n, "name", None) in ("github_settings", "github_error") or
            (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "DEFAULT_REPO" for t in n.targets))]
    mod = types.ModuleType("gh")

    class Secrets(dict):
        def keys(self):
            return super().keys()

    def run(sec):
        mod.st = types.SimpleNamespace(secrets=Secrets(sec))
        exec(compile(ast.Module(body=keep, type_ignores=[]), "gh", "exec"), mod.__dict__)
        return mod.github_settings()

    assert run({"github": {"token": "t", "repo": "a/b"}}) == ("t", "a/b", None)
    assert run({"GITHUB_TOKEN": "t"}) == ("t", "Patriciashomide/PlantMore", None)
    assert run({"github_pat": "t", "repo": "a/b"}) == ("t", "a/b", None)
    assert run({"github": {"token": "t", "repo": "https://github.com/a/b.git"}})[1] == "a/b"
    tok, repo, problem = run({"other": "x"})
    assert tok is None and "other" in problem and "x" not in problem.replace("example", "")
    assert "403" in mod.github_error(types.SimpleNamespace(code=403), "a/b")


def test_add_site_needs_password():
    """The form is shown but locked (greyed, submit disabled) until the team password is entered."""
    a = AppTest.from_file(APP, default_timeout=180)
    a.run()
    a.sidebar.radio[0].set_value("Add a site").run()
    assert any("Password required" in m.value for m in a.markdown)
    sub = lambda: [b for b in a.button if b.label == "Check and add site"][0]  # noqa: E731
    assert [w for w in a.radio if w.key == "add-source"] and sub().disabled
    a.secrets["upload_password"] = "s3cret"
    a.run()
    [t for t in a.text_input if t.key == "add-site-pw"][0].set_value("wrong").run()
    assert a.error and sub().disabled
    [t for t in a.text_input if t.key == "add-site-pw"][0].set_value("s3cret").run()
    assert not sub().disabled


def test_image_analysis_page(tmp_path, monkeypatch):
    """Results of a finished job are shown; starting a new one needs the password."""
    import json

    out = tmp_path / "analysis" / "demo-1"
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps({
        "id": "demo-1", "title": "Demo", "area_ha": 10.0, "years": [2025], "processes": ["lulc"],
        "bounds": [[7.4, 3.8], [7.5, 3.9]], "outputs": {},
        "numbers": {"scenes_2025": 5, "lulc_ha_2025": {"Tree cover": 6.0, "Grassland": 4.0},
                    "agreement_2025": {"overall_pct": 90.0, "kappa": 0.8, "test_points": 50,
                                       "users_pct": {"Tree cover": 92.0, "Grassland": 88.0},
                                       "producers_pct": {"Tree cover": 90.0, "Grassland": 89.0}}}}))
    root = Path(APP).parents[1]
    for p in (root / "results").iterdir():
        if p.name != "analysis":
            (tmp_path / p.name).symlink_to(p)
    monkeypatch.setenv("GEOFOREST_RESULTS", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=300)
    at.secrets["upload_password"] = "test"
    at.run()
    at.sidebar.radio[0].set_value("Image analysis").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Area" in [m.label for m in at.metric]
    assert any("90.0% overall" in c.value for c in at.caption)
    assert any(t.label == "Password" for t in at.text_input)


def test_image_analysis_labelling(tmp_path, monkeypatch):
    """Points can be labelled in the app; accuracy appears after 10 labels; the map class stays hidden."""
    import json

    import pandas as pd

    out = tmp_path / "analysis" / "lab-1"
    out.mkdir(parents=True)
    pts = pd.DataFrame({"point_id": [f"P{i:03d}" for i in range(1, 13)], "lon": 3.89, "lat": 7.44,
                        "reference_class": ""})
    pts.to_csv(out / "points_to_label.csv", index=False)
    pd.DataFrame({"point_id": pts.point_id, "map_class": ["Tree cover"] * 6 + ["Grassland"] * 6}).to_csv(
        out / "sample_key.csv", index=False)
    (out / "points_to_label.kml").write_text("<kml/>")
    (out / "summary.json").write_text(json.dumps({
        "id": "lab-1", "title": "Labels", "area_ha": 10.0, "years": [2025], "processes": ["lulc", "accuracy"],
        "bounds": [[7.4, 3.8], [7.5, 3.9]], "res_m": 10,
        "outputs": {"points_to_label": {"csv": "points_to_label.csv", "kml": "points_to_label.kml", "year": 2025,
                                        "n": 12}},
        "numbers": {"scenes_2025": 5, "lulc_ha_2025": {"Tree cover": 6.0, "Grassland": 4.0}}}))
    root = Path(APP).parents[1]
    for p in (root / "results").iterdir():
        if p.name != "analysis":
            (tmp_path / p.name).symlink_to(p)
    monkeypatch.setenv("GEOFOREST_RESULTS", str(tmp_path))
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    at.sidebar.radio[0].set_value("Image analysis").run()
    labels = [b.label for b in at.button if b.key and b.key.startswith("an-c-")]
    assert labels == ["Tree cover", "Grassland", "Not sure / can't tell"]
    for _ in range(10):
        [b for b in at.button if b.key and b.key.startswith("an-c-") and b.label == "Tree cover"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    m = {x.label: x.value for x in at.metric}
    assert m["Overall accuracy (area-weighted), preliminary"].startswith("60.0%")   # 6 of 6 Tree cover, 0 of 4 Grassland
    assert any("Preliminary" in w.value for w in at.warning)
