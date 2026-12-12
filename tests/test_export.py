import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("matplotlib")
from rasterio.io import MemoryFile  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from plantmore import export as E  # noqa: E402
from plantmore.site import Grid  # noqa: E402

G = Grid(from_origin(597800.0, 823000.0, 0.5, 0.5), (200, 300), "EPSG:32631", 0.5)


def test_geotiff_bytes_roundtrip():
    a = np.arange(200 * 300, dtype="float32").reshape(200, 300)
    b = E.geotiff_bytes(a, G.transform, G.crs, nodata=np.nan, descriptions=["x"])
    with MemoryFile(b) as m, m.open() as r:
        assert r.crs.to_epsg() == 32631 and r.res == (0.5, 0.5) and r.descriptions == ("x",)
        assert np.array_equal(r.read(1), a)


def test_cover_layer():
    c = np.array([[np.nan, 12.4, 100.0, 0.0]])
    assert E.cover_layer(c).tolist() == [[255, 12, 100, 0]]


def test_package_and_geojson():
    df = pd.DataFrame({"Type": ["Larger tree", "Young tree or seedling"], "Latitude": [7.44, 7.441],
                       "Longitude": [3.89, 3.891], "Confidence": [0.8, np.nan]})
    gj = json.loads(E.plants_geojson(df))
    assert len(gj["features"]) == 2 and gj["features"][1]["properties"]["Confidence"] is None
    z = zipfile.ZipFile(io.BytesIO(E.data_package({"a.tif": b"123", "plants.geojson": E.plants_geojson(df)}, "hi")))
    assert sorted(z.namelist()) == ["README.txt", "a.tif", "plants.geojson"]


def test_bulletin_pdf_two_pages():
    rgb = np.full((3,) + G.shape, 120.0)
    rgb[:, :20] = np.nan
    change = np.zeros(G.shape, "uint8"); change[50:60, 50:80] = 1; change[100:110, 100:120] = 2
    plant = np.zeros(G.shape, bool); plant[120:180, 200:280] = True
    zones = pd.DataFrame({"Zone": ["A1", "A2"], "Plantable (ha)": [0.5, 0.2], "Seedlings": [640, 256]})
    info = {"site": "Test site", "flight_a": "Dec 2026", "flight_b": "Nov 2022", "dry_flight": "Dec 2026",
            "kpis": [("Trees and young plants", "1,234"), ("Plantable area", "4.8 ha")],
            "notes": ["Estimates until field checks."], "refs": ["Woebbecke et al. 1995"]}
    ndvi = {"a": np.full(G.shape, 0.6), "b": np.full(G.shape, 0.5)}
    pdf = E.bulletin_pdf(info, rgb, G, np.array([[597850.0, 822950.0]]), np.array([[597860.0, 822940.0]]),
                         change, plant, zones, ndvi)
    pdfium = pytest.importorskip("pypdfium2")
    assert pdf.startswith(b"%PDF") and len(pdfium.PdfDocument(pdf)) == 2
    pdf2 = E.bulletin_pdf(info, rgb, G, None, None, change, plant, zones.iloc[0:0], None)
    assert pdf2.startswith(b"%PDF")
