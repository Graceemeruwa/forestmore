"""Run the workflow for one site: boundary + flights -> results."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from . import planner
from .flight import Flight
from .sources import local_flights, new_flights


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def plan(config: dict, flights: list[Flight]) -> list[dict]:
    """What would run for each flight, based on its flight record."""
    return [{"date": str(f.date), "analyses": f.supported()} for f in flights]


def run_site(config_path: str | Path, dry_run: bool = False) -> list[dict]:
    cfg = load_config(config_path)
    src = cfg["flights"]
    if src["source"] == "local":
        flights = local_flights(src["location"])
    else:
        from .sources import gdrive_sync

        flights = local_flights(gdrive_sync(src["location"], Path("data") / cfg["site"]["name"] / "flights"))

    results_dir = Path(cfg["outputs"]["results_dir"]) / cfg["site"]["name"]
    todo = new_flights(flights, results_dir)
    steps = plan(cfg, todo)
    if dry_run:
        return steps

    from .aoi import load_boundary

    site = load_boundary(cfg["site"]["boundary"], cfg["site"]["crs"])
    for flight in todo:
        out = results_dir / str(flight.date)
        out.mkdir(parents=True, exist_ok=True)
        # prepare -> analyse -> save; analysis steps are added as modules are finished
        summary = {
            "date": str(flight.date),
            "site_area_ha": float(site["area_ha"].iloc[0]),
            "analyses": flight.supported(),
        }
        (out / "done.json").write_text(json.dumps(summary, indent=2))
    return steps


def seedling_table(cfg: dict, plantable_ha: float) -> list[dict]:
    p = cfg["planting"]
    return [
        {"species": s["name"], **planner.seedlings_needed(plantable_ha, s["spacing_m"], s["layout"], p["replacement_allowance"])}
        for s in p["species"]
    ]
