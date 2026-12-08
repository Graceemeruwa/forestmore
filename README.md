# PlantMore - plantation monitoring made easy

Plug-and-play workflow for monitoring tree planting sites from drone (UAV) imagery.
Upload a site boundary (shapefile, KML or GeoJSON), point it at a folder of drone
flights, and the workflow clips, aligns and analyses every flight, then keeps the
results up to date as new flights are added.

First site: Awba Dam replanting area, University of Ibadan, Oyo State, Nigeria
(2022 and 2026 RGB flights).

## What it produces

| Output | Needs |
|---|---|
| Canopy cover and change between flights | RGB orthomosaic |
| Tree count and crown outlines | RGB orthomosaic (better with a DSM) |
| Greenness score (VARI / ExG) | RGB orthomosaic - relative indicator, not NDVI |
| NDVI | Multispectral camera with near-infrared only |
| Height growth | DSM for each flight (or raw photos to build one) |
| Zone summary (stems/ha, cover, gaps, survival) | Zone map or zones drawn from imagery |
| Plantable area and seedlings needed | Exclusion rules and spacing per species |
| Trend between flights | Sentinel-2 (free, 10 m) |

The workflow reads each flight's record (`flight.yaml`) and only runs what the data
supports. A colour-only flight is never reported as NDVI.

## How it works

```
site boundary (shp/kml/geojson)
        |
flight folder (Drive or local) -> new flight found -> flight.yaml checked
        |
prepare: reproject, clip to boundary, align to reference flight
        |
analyse: cover, trees, greenness, zones, plantable area, seedlings
        |
results/<site>/<flight_date>/  ->  web app reads results
```

## Layout

```
config/            site settings (boundary, exclusion rules, spacing)
src/plantmore/     workflow code
  aoi.py           load and check an uploaded boundary
  flight.py        flight record and what each flight can support
  prep.py          reproject, clip, align
  indices.py       RGB greenness indices
  cover.py         canopy / no canopy map
  trees.py         tree detection (DeepForest)
  planner.py       plantable area and seedling numbers
  zones.py         per-zone summary
  sources.py       fetch flights from a local folder or Google Drive
  pipeline.py      runs everything for one site
app/               Streamlit web app
tests/
```

## Quick start

```
pip install -e ".[geo]"
plantmore run --site config/awba.yaml
```

## Status

Starter version. Cover, tree detection, alignment and Drive access are scaffolded and
will be finished once the sample imagery has been checked. Planner and greenness
indices are working and tested.

## Credentials

Never commit keys. Google Drive access uses a service account key supplied at run time
through the `PLANTMORE_GDRIVE_KEY` environment variable or a CI secret.

## Credit

App design and approach adapted from ForestSight (forestsight.streamlit.app).
Sharing terms and credit to be agreed with the ForestSight team.
