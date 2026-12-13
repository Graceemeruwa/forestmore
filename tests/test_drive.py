import pytest

from plantmore.drive import flight_name, plan_flights


@pytest.mark.parametrize("path,expected", [
    ("August_2022/August 2022 Orthomosaic .tif", "2022-08"),
    ("February_2022/RGB Image/Awba Dam.tif", "2022-02"),
    ("May_2022/May 2022.tif", "2022-05"),
    ("November_2022/November 2022.tif", "2022-11"),
    ("2026-02_awba/ortho.tif", "2026-02"),
    ("flight_202603/ortho.tif", "2026-03"),
    ("Sept 2026/ortho.tif", "2026-09"),
    ("Mar2026/ortho.tif", "2026-03"),
    ("ortho_final.tif", None),
    ("2026/ortho.tif", None),
    ("Mayfield 2026/ortho.tif", None),  # 'mayfield' is not a month
])
def test_flight_name(path, expected):
    assert flight_name(path) == expected


def test_plan_flights_skips_done_duplicates_and_non_tif():
    files = [
        ("May_2022/May 2022.tif", "a"),
        ("May_2022/May 2022 copy.tif", "b"),
        ("May_2022/report.pdf", "c"),
        ("November_2022/November 2022.tif", "d"),
        ("misc/ortho.tif", "e"),
        ("February_2026/ortho.tif", "f"),
    ]
    plan = plan_flights(files, done={"2022-11"})
    assert sorted(p["name"] for p in plan) == ["2022-05", "2026-02"]
    assert {p["name"]: p["id"] for p in plan}["2022-05"] == "a"


def test_matrix_output_skips_processed(tmp_path, monkeypatch, capsys):
    import json

    import plantmore.drive as d

    monkeypatch.setattr(d, "list_drive_tifs", lambda fid: [
        ("May_2022/May 2022.tif", "a"), ("November_2022/November 2022.tif", "b")])
    (tmp_path / "2022-05").mkdir()
    (tmp_path / "2022-05" / "summary.json").write_text("{}")
    d.main(["FOLDER", str(tmp_path)])
    assert json.loads(capsys.readouterr().out) == {
        "include": [{"name": "2022-11", "id": "b", "path": "November_2022/November 2022.tif"}]}
    d.main(["FOLDER", str(tmp_path), "--all"])
    assert len(json.loads(capsys.readouterr().out)["include"]) == 2


def test_plan_flights_dates_for_undated_names():
    files = [("Awba_dam.tif", "a"), ("Copy of November 2022.tif", "b"), ("Awba-dam(SF).xlsx", "c")]
    assert [f["name"] for f in plan_flights(files)] == ["2022-11"]
    got = plan_flights(files, {"2022-11"}, {"awba_dam.tif": "2026-12"})
    assert got == [{"name": "2026-12", "id": "a", "path": "Awba_dam.tif"}]
