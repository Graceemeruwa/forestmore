"""Tree detection: coordinate conversion, CSV output, CLI, and (optionally) the real model."""

import importlib.util
import sys
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from plantmore import trees as T  # noqa: E402
from plantmore.cli import main  # noqa: E402

DATA = Path(__file__).parent / "data"
sys.path.insert(0, str(Path(__file__).parent))


def test_boxes_to_table_coordinates():
    tr = from_origin(598000.0, 822600.0, 0.1, 0.1)
    boxes = pd.DataFrame({"xmin": [10.0], "ymin": [20.0], "xmax": [30.0], "ymax": [40.0], "score": [0.8]})
    t = T.boxes_to_table(boxes, tr, "EPSG:32631")
    assert list(t.columns) == T.CSV_COLUMNS
    r = t.iloc[0]
    assert r.x == pytest.approx(598002.0) and r.y == pytest.approx(822597.0)
    assert r.crown_w_m == pytest.approx(2.0) and r.crown_h_m == pytest.approx(2.0)
    assert r.crown_area_m2 == pytest.approx(np.pi, abs=0.01)
    assert 3.88 < r.lon < 3.90 and 7.43 < r.lat < 7.45


def test_boxes_to_table_empty():
    t = T.boxes_to_table(None, from_origin(0, 0, 1, 1), "EPSG:32631")
    assert len(t) == 0 and list(t.columns) == T.CSV_COLUMNS


class FakeModel:
    class model:
        score_thresh = 0.5

    def predict_tile(self, path, **kw):
        assert kw["dataloader_strategy"] == "window"
        return pd.DataFrame({"xmin": [0, 100], "ymin": [0, 100], "xmax": [20, 110], "ymax": [20, 110],
                             "score": [0.9, 0.05]})


def _tiled_rgb(path):
    prof = dict(driver="GTiff", width=512, height=512, count=3, dtype="uint8", crs="EPSG:32631",
                transform=from_origin(598000, 822600, 0.1, 0.1), tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **prof) as d:
        d.write(np.zeros((3, 512, 512), "uint8"))


def test_detect_trees_filters_and_writes(tmp_path):
    p = tmp_path / "rgb.tif"
    _tiled_rgb(p)
    t = T.detect_trees(p, tmp_path / "trees.csv", model=FakeModel(), min_score=0.1)
    assert len(t) == 1 and t.iloc[0].score == 0.9
    assert len(pd.read_csv(tmp_path / "trees.csv")) == 1


def test_detect_trees_needs_tiled(tmp_path):
    p = tmp_path / "strip.tif"
    with rasterio.open(p, "w", driver="GTiff", width=10, height=10, count=3, dtype="uint8",
                       crs="EPSG:32631", transform=from_origin(0, 0, 0.1, 0.1)) as d:
        d.write(np.zeros((3, 10, 10), "uint8"))
    with pytest.raises(ValueError, match="tiled"):
        T.detect_trees(p, tmp_path / "x.csv", model=FakeModel())


def test_cli_trees(tmp_path, monkeypatch, capsys):
    p = tmp_path / "rgb.tif"
    _tiled_rgb(p)
    monkeypatch.setattr(T, "load_model", lambda: FakeModel())
    main(["trees", str(p), "--out", str(tmp_path / "t.csv")])
    assert json.loads(capsys.readouterr().out)["crowns"] == 1


def test_process_writes_tiled_rgb_for_trees(tmp_path):
    from test_process import make_ortho

    from plantmore.process import process_flight

    src = tmp_path / "o.tif"
    make_ortho(src)
    process_flight(src, tmp_path / "out", "f", res=0.1, display_res=0.2, write_rgb=True, strip_rows=37)
    with rasterio.open(tmp_path / "out" / "f" / "rgb_work.tif") as r:
        assert r.count == 3 and r.profile["tiled"] and r.res == pytest.approx((0.1, 0.1))
        a = r.read()
        assert a[:, 0, 0].tolist() == [0, 0, 0]                 # empty border stays black
        g = a[:, 100, 60]
        assert g[1] > g[0] and g[1] > g[2]                      # green half is green


@pytest.mark.skipif(not (importlib.util.find_spec("deepforest") and os.environ.get("RUN_DEEPFOREST")),
                    reason="set RUN_DEEPFOREST=1 with deepforest installed")
def test_real_model_on_real_clip(tmp_path):
    t = T.detect_trees(DATA / "clip10_2022-11.tif", tmp_path / "t.csv", min_score=0.1)
    assert 10 <= len(t) <= 60
    assert (t["score"] >= 0.1).all()
    with rasterio.open(DATA / "clip10_2022-11.tif") as s:
        b = s.bounds
    assert t["x"].between(b.left, b.right).all() and t["y"].between(b.bottom, b.top).all()
    assert t["crown_w_m"].between(0.3, 10).all()
