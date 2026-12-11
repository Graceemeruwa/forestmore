# PlantMore - plantation monitoring made easy

Drone (UAV) monitoring for tree-planting sites. Put orthomosaics in a Google Drive
folder; GitHub processes each new flight automatically and the web app shows the
results. Upload any site boundary in the app to get the figures for that area.

First site: Awba Dam replanting area, University of Ibadan, Oyo State, Nigeria
(RGB flights Feb, May, Aug and Nov 2022; more flights are picked up automatically).

## What it produces

| Output | How | Notes |
|---|---|---|
| Green cover | Excess Green index on 10 cm imagery | Any green vegetation; water excluded |
| Greenness score | Median Excess Green of the land | RGB camera: relative score, not NDVI |
| Water | Grey, smooth areas agreed across flights | |
| Larger trees | DeepForest crown detector on 10 cm imagery, with a 0-1 confidence score | Dry-season flights; uncalibrated |
| Young trees and seedlings | Small, round, strongly green crowns (0.45-2.3 m) on the 3 cm image | Dry-season flights; weeds of similar shape can be counted |
| Plant positions | Latitude, longitude and crown width (east-west, north-south) per plant | Crown width, not height |
| Change | Cells that became green / lost green between two flights | Compare same-season flights |
| Plantable ground | Open ground in a dry-season flight, away from water and existing plants | Roads and paths not yet separated |
| Seedlings | 10,000 / s² per ha (square), 10,000 / (0.866 s²) (triangular), plus replacements | |
| Zones | The department's zone map (upload), or temporary blocks until it is added | Per-zone table and download |
| Satellite trend | Sentinel-2 NDVI (10 m), weekly, with same-season comparison by year | Microsoft Planetary Computer, no account needed |

## How it runs

```
Google Drive folder (one subfolder per flight, e.g. "February_2026/ortho.tif")
   |  daily: .github/workflows/process-flights.yml
   v
discover new flights -> download -> process (10 cm) -> detect trees -> app layers
   |
results/awba/<YYYY-MM>/   summary.json, footprint, display image, cover, greenness, trees.csv
results/awba/site_boundary.geojson, flights.json
results/awba/s2_ndvi.csv  weekly: .github/workflows/satellite.yml
   |
app/streamlit_app.py  (Streamlit Community Cloud)
```

Adding a flight: put the orthomosaic (GeoTIFF, RGB, projected in metres) in the Drive
folder, inside a folder or file name that contains the month and year (for example
`March_2027/ortho.tif` or `2027-03_awba.tif`). The next daily run processes it. To run
at once: GitHub -> Actions -> process flights -> Run workflow.

Full-resolution (10 cm) products of each run can be downloaded from that run's page for 30 days.

## Run the app locally

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy the app (Streamlit Community Cloud, free)

1. Go to share.streamlit.io and sign in with GitHub.
2. Create app -> repository `Graceemeruwa/forestmore`, branch `main`, file `app/streamlit_app.py`.
3. Deploy. The app redeploys whenever results are updated in the repo.

No secrets are needed: Drive (public link) and Sentinel-2 need no credentials.

## Command line

```
pip install -e ".[geo,trees,satellite,drive]"
plantmore process ortho.tif --name 2022-11 --out results/awba --write-rgb
plantmore seedlings ortho.tif --out results/awba/2022-11/seedlings.csv
plantmore trees results/awba/2022-11/rgb_work.tif --out results/awba/2022-11/trees.csv
plantmore boundary results/awba --out results/awba/site_boundary.geojson
plantmore s2 --boundary results/awba/site_boundary.geojson --out results/awba/s2_ndvi.csv
```

## Tests

```
pip install -e ".[geo,satellite,dev]" -r requirements.txt
pytest -q                       # RUN_DEEPFOREST=1 also runs the real tree model on a real clip
```

## Layout

```
src/plantmore/   process.py (per flight), site.py (water, change, plantable, zones),
                 trees.py, s2.py, drive.py, render.py, aoi.py, planner.py, cli.py
app/             Streamlit app
results/         outputs per site (written by the workflows)
tests/           unit and end-to-end tests
```

## Known limits

- RGB camera: no NDVI from the drone; greenness is relative.
- Tree and seedling counts are uncalibrated until compared with hand-counted plots; wet-season counts are not reliable.
- Species are not identified: an RGB camera cannot separate species reliably without labelled field examples.
- Plantable ground does not yet exclude roads, paths, buildings or very recent planting rows.
- No elevation models, so no tree heights or slope rules.

## Credit

App design and approach adapted from ForestSight. Sharing terms and credit to be
agreed with the ForestSight team.
