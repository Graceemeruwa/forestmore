import pytest

folium = pytest.importorskip("folium")   # the app's map library; not installed in the light CI run

from plantmore import mapframe as F


def test_degrees_minutes():
    assert F.dm(7.44, "N", "S") == "7°26.40'N"
    assert F.dm(-3.5, "E", "W") == "3°30.00'W"


def test_ticks_fit_site_span():
    t = F.ticks(3.889, 3.901)          # about 1.3 km
    assert 3 <= len(t) <= 6 and all(3.889 <= v <= 3.901 for v in t)


def test_folium_frame_adds_north_arrow_and_graticule():
    m = folium.Map(location=[7.44, 3.89], zoom_start=16, control_scale=True)
    html = F.add_frame(m).get_root().render()
    assert "gf-frame" in html and "gf-north" in html and "latLngToContainerPoint" in html


def test_frame_coordinates_optional():
    m = folium.Map(location=[7.44, 3.89], zoom_start=16, control_scale=True)
    html = F.add_frame(m, coordinates=False).get_root().render()
    assert "var COORDS = false" in html and "gf-north" in html
