import io
import json
import urllib.error
import zipfile

import pytest
import yaml

from plantmore import sites as S

FOLDER = "1WcmgbjRqn4mLZYa-nXBeHsW85cRUCqN-"
FILE = "1UYgA-kgsBJuUp7XdOofptJAgV0CjAZDM"


@pytest.mark.parametrize("link,expected", [
    (f"https://drive.google.com/drive/folders/{FOLDER}?usp=sharing", ("folder", FOLDER)),
    (f"https://drive.google.com/drive/u/0/folders/{FOLDER}", ("folder", FOLDER)),
    (f"https://drive.google.com/file/d/{FILE}/view?usp=drive_link", ("file", FILE)),
    (f"https://drive.google.com/open?id={FILE}", ("file", FILE)),
    (f"https://drive.google.com/uc?export=download&id={FILE}", ("file", FILE)),
    (f"  {FOLDER} ", ("folder", FOLDER)),
])
def test_parse_drive_link(link, expected):
    assert S.parse_drive_link(link) == expected


@pytest.mark.parametrize("bad", ["", "https://example.com/x.tif", "https://drive.google.com/drive/my-drive", "abc"])
def test_parse_drive_link_rejects(bad):
    with pytest.raises(ValueError):
        S.parse_drive_link(bad)


def test_slugify():
    assert S.slugify("Awba Dam, UI (2026)") == "awba-dam-ui-2026"
    with pytest.raises(ValueError):
        S.slugify("!!!")


def test_site_files_folder_and_zip():
    slug, files = S.site_files("Botanical Garden", f"https://drive.google.com/drive/folders/{FOLDER}",
                               '{"type": "FeatureCollection", "features": []}')
    assert slug == "botanical-garden"
    assert set(files) == {"sites/botanical-garden/site.yaml", "sites/botanical-garden/boundary.geojson"}
    cfg = yaml.safe_load(files["sites/botanical-garden/site.yaml"])
    assert cfg["imagery"] == {"type": "folder", "id": FOLDER,
                              "link": f"https://drive.google.com/drive/folders/{FOLDER}"}
    z = zipfile.ZipFile(io.BytesIO(S.package_zip(files)))
    assert sorted(z.namelist()) == sorted(files)


def test_site_files_single_image_needs_month():
    link = f"https://drive.google.com/file/d/{FILE}/view"
    with pytest.raises(ValueError, match="flight month"):
        S.site_files("Plot 7", link)
    with pytest.raises(ValueError):
        S.site_files("Plot 7", link, flight_month="2026-13")
    slug, files = S.site_files("Plot 7", link, flight_month="2026-02")
    assert yaml.safe_load(files[f"sites/{slug}/site.yaml"])["imagery"]["flight"] == "2026-02"
    assert f"sites/{slug}/boundary.geojson" not in files


BOX = json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": {
    "type": "Polygon", "coordinates": [[[3.89, 7.44], [3.892, 7.44], [3.892, 7.442], [3.89, 7.442], [3.89, 7.44]]]}}]})


def test_site_files_satellite_only_and_both():
    slug, files = S.site_files("River Reserve", None, BOX, source="satellite", satellite_from=2020)
    cfg = yaml.safe_load(files[f"sites/{slug}/site.yaml"])
    assert "imagery" not in cfg and cfg["sources"] == "satellite"
    assert cfg["satellite"] == {"every_dry_season": True, "from": 2020}
    with pytest.raises(ValueError, match="boundary"):
        S.site_files("River Reserve", None, None, source="satellite")
    with pytest.raises(ValueError):
        S.site_files("River Reserve", None, BOX, source="satellite", satellite_from=2010)
    slug, files = S.site_files("Teak Block", f"https://drive.google.com/drive/folders/{FOLDER}", BOX, source="both")
    cfg = yaml.safe_load(files[f"sites/{slug}/site.yaml"])
    assert cfg["imagery"]["id"] == FOLDER and cfg["satellite"]["every_dry_season"]
    with pytest.raises(ValueError):
        S.site_files("Teak Block", "", BOX, source="both")
    S.site_files("Teak Block", f"https://drive.google.com/drive/folders/{FOLDER}", None, source="both")
    assert S.plan_site(yaml.safe_load(S.site_files("River Reserve", None, BOX, source="satellite")[1][
        "sites/river-reserve/site.yaml"]), set(), lister=lambda f: 1 / 0) == []


def test_prepare_satellite_sites(tmp_path):
    for path, data in S.site_files("River Reserve", None, BOX, source="satellite")[1].items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(data)
    assert S.prepare_satellite_sites(tmp_path / "sites", tmp_path / "results", log=lambda *a: None) == ["river-reserve"]
    assert (tmp_path / "results/river-reserve/site_boundary.geojson").exists()
    assert S.prepare_satellite_sites(tmp_path / "sites", tmp_path / "results", log=lambda *a: None) == []


def test_satellite_only_months():
    from plantmore.s2 import satellite_months

    assert satellite_months({"satellite": {"every_dry_season": True, "from": 2022}}, [], today="2026-12-15") == [
        "2022-12", "2023-12", "2024-12", "2025-12", "2026-12"]


def _write_site(root, slug, cfg, boundary=False):
    d = root / slug
    d.mkdir(parents=True)
    (d / "site.yaml").write_text(yaml.safe_dump(cfg))
    if boundary:
        (d / "boundary.geojson").write_text("{}")


def test_plan_all_across_sites(tmp_path):
    sites, results = tmp_path / "sites", tmp_path / "results"
    _write_site(sites, "awba", {"title": "Awba", "imagery": {"type": "folder", "id": "F1"}}, boundary=True)
    _write_site(sites, "plot7", {"title": "Plot 7", "imagery": {"type": "file", "id": "X9", "flight": "2026-02"}})
    _write_site(sites, "broken", {"title": "Broken", "imagery": {"type": "folder", "id": "BAD"}})
    (results / "awba" / "2022-05").mkdir(parents=True)
    (results / "awba" / "2022-05" / "summary.json").write_text("{}")

    def lister(fid):
        if fid == "BAD":
            raise RuntimeError("folder not shared")
        return [("May_2022/may.tif", "a"), ("November_2022/nov.tif", "b")]

    logs = []
    rows = S.plan_all(sites, results, lister=lister, log=logs.append)
    assert {(r["site"], r["name"]) for r in rows} == {("awba", "2022-11"), ("plot7", "2026-02")}
    assert any("broken" in m for m in logs)
    assert len(S.plan_all(sites, results, reprocess=True, lister=lister, log=logs.append)) == 3
    loaded = S.load_sites(sites)
    assert loaded["awba"]["boundary_path"].endswith("boundary.geojson") and loaded["plot7"]["boundary_path"] is None


def test_cli_plan(tmp_path, capsys, monkeypatch):
    sites = tmp_path / "sites"
    _write_site(sites, "plot7", {"title": "Plot 7", "imagery": {"type": "file", "id": "X9", "flight": "2026-02"}})
    S.main(["plan", "--sites", str(sites), "--results", str(tmp_path / "results")])
    assert json.loads(capsys.readouterr().out) == {"include": [
        {"site": "plot7", "name": "2026-02", "id": "X9", "path": "2026-02.tif"}]}


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_commit_files_creates_and_updates():
    calls = []

    def opener(req):
        calls.append((req.get_method(), req.full_url, json.loads(req.data) if req.data else None,
                      req.headers.get("Authorization")))
        if req.get_method() == "GET":
            if "exists" in req.full_url:
                return FakeResp(json.dumps({"sha": "abc"}).encode())
            raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
        return FakeResp(b"{}")

    out = S.commit_files({"sites/new/site.yaml": b"x", "sites/exists/site.yaml": b"y"}, "o/r", "TKN", "msg",
                         opener=opener)
    assert out == ["sites/new/site.yaml", "sites/exists/site.yaml"]
    puts = [c for c in calls if c[0] == "PUT"]
    assert "sha" not in puts[0][2] and puts[1][2]["sha"] == "abc"
    assert puts[0][2]["message"] == "msg" and puts[0][3] == "Bearer TKN"
    assert puts[0][1] == "https://api.github.com/repos/o/r/contents/sites/new/site.yaml"


def test_commit_files_raises_on_auth_error():
    def opener(req):
        raise urllib.error.HTTPError(req.full_url, 401, "bad token", {}, None)

    with pytest.raises(urllib.error.HTTPError):
        S.commit_files({"a": b"x"}, "o/r", "bad", "m", opener=opener)


def test_merge_results_with_and_without_site_boundary(tmp_path):
    gpd = pytest.importorskip("geopandas")
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from shapely.geometry import box
    from test_process import make_ortho

    from plantmore.process import process_flight

    sites, results, inc = tmp_path / "sites", tmp_path / "results", tmp_path / "incoming"
    # site A: no boundary file -> footprint; site B: own boundary
    _write_site(sites, "a", {"title": "Site A", "imagery": {"type": "folder", "id": "F"}})
    _write_site(sites, "b", {"title": "Site B", "imagery": {"type": "folder", "id": "G"}})
    gpd.GeoDataFrame(geometry=[box(597805, 822985, 597810, 822990)], crs=32631).to_file(
        sites / "b" / "boundary.geojson", driver="GeoJSON")
    for site in ("a", "b"):
        src = tmp_path / f"{site}.tif"
        make_ortho(src)
        process_flight(src, inc / site, "2022-11", res=0.1, display_res=0.2)
    # an old result for site a that must be replaced
    (results / "a" / "2022-11").mkdir(parents=True)
    (results / "a" / "2022-11" / "old.txt").write_text("x")
    touched = S.merge_results(inc, results, sites, log=lambda *a: None)
    assert touched == ["a", "b"]
    assert not (results / "a" / "2022-11" / "old.txt").exists()
    ba = gpd.read_file(results / "a" / "site_boundary.geojson").to_crs(32631).area.sum()
    bb = gpd.read_file(results / "b" / "site_boundary.geojson").to_crs(32631).area.sum()
    assert ba == pytest.approx(256, rel=0.1) and bb == pytest.approx(25, rel=0.01)
    assert json.loads((results / "b" / "site.json").read_text())["title"] == "Site B"
    assert len(json.loads((results / "a" / "flights.json").read_text())) == 1


def test_delete_site_builds_one_commit_without_the_site():
    import io
    import json as _json

    calls = []
    tree = {"truncated": False, "tree": [
        {"path": "app/x.py", "mode": "100644", "type": "blob", "sha": "a"},
        {"path": "sites/baasi/site.yaml", "mode": "100644", "type": "blob", "sha": "b"},
        {"path": "results/baasi/satellite/2026-12/s2_ndvi.tif", "mode": "100644", "type": "blob", "sha": "c"},
        {"path": "results/baasi-two/site.json", "mode": "100644", "type": "blob", "sha": "d"},
        {"path": "results", "mode": "040000", "type": "tree", "sha": "t"}]}

    class R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req):
        calls.append((req.get_method(), req.full_url, req.data))
        u = req.full_url
        if "/git/ref/heads/" in u:
            out = {"object": {"sha": "head"}}
        elif "/git/commits/head" in u:
            out = {"tree": {"sha": "tree0"}}
        elif "recursive=1" in u:
            out = tree
        elif u.endswith("/git/trees"):
            out = {"sha": "tree1"}
        elif u.endswith("/git/commits"):
            out = {"sha": "commit1"}
        else:
            out = {}
        return R(_json.dumps(out).encode())

    assert S.delete_site("baasi", "o/r", "t", opener=opener) == 2
    posted = _json.loads([c for c in calls if c[1].endswith("/git/trees")][0][2])
    assert [e["path"] for e in posted["tree"]] == ["app/x.py", "results/baasi-two/site.json"]
    assert calls[-1][0] == "PATCH"
    with pytest.raises(ValueError):
        S.delete_site("../awba", "o/r", "t", opener=opener)
