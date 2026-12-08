import base64
import io

import numpy as np
import pytest

pytest.importorskip("rasterio")
from PIL import Image  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from plantmore import render as R  # noqa: E402
from plantmore.site import Grid  # noqa: E402

G = Grid(from_origin(597800.0, 823000.0, 1.0, 1.0), (100, 200), "EPSG:32631", 1.0)


def decode(url):
    head, data = url.split(",", 1)
    return head, Image.open(io.BytesIO(base64.b64decode(data)))


def test_bounds_near_awba():
    _, b = R.to_4326(np.zeros(G.shape, "uint8"), G)
    (s, w), (n, e) = b
    assert 7.43 < s < n < 7.45 and 3.88 < w < e < 3.90
    assert (e - w) * 110_000 == pytest.approx(200, rel=0.05)
    assert (n - s) * 110_000 == pytest.approx(100, rel=0.05)


def test_mask_overlay_colours_and_transparency():
    m = np.zeros(G.shape, bool)
    m[:, :100] = True
    url, _ = R.mask_overlay(m, G, R.WATER)
    head, im = decode(url)
    assert head.startswith("data:image/png")
    a = np.asarray(im)
    assert a.shape[2] == 4
    assert tuple(a[50, 10]) == R.WATER and a[50, -10, 3] == 0


def test_cover_overlay_shading():
    c = np.full(G.shape, np.nan, "float32")
    c[:, :100] = 0
    c[:, 100:] = 100
    _, im = decode(R.cover_overlay(c, G)[0])
    a = np.asarray(im)
    assert tuple(a[50, 10, :3]) == R.OPEN[:3] and tuple(a[50, -10, :3]) == R.GREEN[:3]
    c2 = np.full(G.shape, np.nan, "float32")
    _, im2 = decode(R.cover_overlay(c2, G)[0])
    assert np.asarray(im2)[..., 3].max() == 0


def test_rgb_overlay_webp_with_alpha():
    rgb = np.full((3,) + G.shape, 120, "float32")
    rgb[:, :, :50] = np.nan
    head, im = decode(R.rgb_overlay(rgb, G)[0])
    assert head.startswith("data:image/webp") and im.mode == "RGBA"
    a = np.asarray(im)
    assert a[50, 5, 3] == 0 and a[50, 150, 3] == 255


def test_classes_and_downscale():
    c = np.zeros((10, 5000), "uint8")
    c[:, :2500] = 1
    g = Grid(from_origin(597800.0, 823000.0, 0.1, 0.1), c.shape, "EPSG:32631", 0.1)
    url, _ = R.classes_overlay(c, g, {1: R.GAIN})
    _, im = decode(url)
    assert max(im.size) <= 2400
