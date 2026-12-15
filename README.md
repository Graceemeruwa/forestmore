# GeoForest - Geospatial Forest Monitoring

Monitoring of forest restoration sites from drone (UAV) images, Sentinel-2 satellite images, or both. Put drone
orthomosaics in a Google Drive folder, or give only a site boundary for satellite monitoring; GitHub processes
everything automatically and the web app shows the results.

First site: Awba Dam Rehabilitation Site, University of Ibadan, Oyo State, Nigeria (RGB drone flights of
November 2022 and December 2026, the survey's elevation model, and a Sentinel-2 map for every dry season from
2022 on).

## What it produces

| Output | Source | How |
|---|---|---|
| Vegetation (NDVI) | Satellite | Sentinel-2 L2A, 10 m; one map per dry season (mid-December, median of clear scenes within about 45 days), every year, added automatically |
| Water | Satellite | Median MNDWI above -0.2, for each date |
| Vegetation change | Drone | Green share averaged over about 5 m; vegetated at 50% or more; became vegetated, lost, denser, thinner |
| Change analysis | Drone + satellite | Three rows: first flight (drone), middle dry season (satellite, NDVI threshold matched to the drone), latest flight (drone) |
| Larger trees | Drone | DeepForest crown detector on 10 cm imagery, confidence 0.3 or more |
| Young trees and seedlings | Drone | Small, round, strongly green crowns (0.45-2.3 m) on the 3 cm image |
| Tree crowns and heights | Drone elevation model | Tree tops at least 2 m above an estimated ground level |
| Species | Field inventory sample | Shares and measured heights per species |
| Plantable ground and seedlings | Drone | Open ground in a dry-season flight, away from water and plants; 10,000 / s² per ha plus 15% replacements |
| Zones | Upload | The department's zone map, or temporary 100 m blocks until it is added |
| Tree height before planting | Meta/WRI 1 m canopy height map | Pre-planting baseline (Jan 2020 images over Awba) |
| Downloads | Both | Two-page PDF bulletin and a zip of GeoTIFF maps, plant points, zone table and boundary |

A site with no drone images (satellite only) gets the NDVI maps, vegetated area, water and change maps.

## Add a site (plug and play)

In the app, open **Add a site** and choose what you have:

- **Drone images only**: a Google Drive link (a folder with one orthomosaic per flight, month and year in the
  folder or file name, or a single GeoTIFF with its flight month); boundary optional.
- **Satellite only**: the site boundary (zipped shapefile, KML/KMZ, GeoJSON or GeoPackage) and the first year;
  a Sentinel-2 map is made for every dry season from that year on, and each new year is added automatically.
- **Drone and satellite**: both of the above.

The app checks the link and the boundary, then either

- saves the site to GitHub itself, if the owner has added a token to the app's Streamlit secrets:

  ```toml
  # Streamlit Cloud -> app -> Settings -> Secrets
  [github]
  token = "a fine-grained token with Contents: read and write on this repository"
  repo = "Patriciashomide/PlantMore"
  ```

- or gives a zip with a `sites/<name>` folder to upload on GitHub (Add file -> Upload files). Anyone with write
  access can do this.

Either way, the change to `sites/` starts processing. Each site lives in `sites/<name>/site.yaml`
(+ optional `boundary.geojson`); results go to `results/<name>/`.

## How it runs

```
sites/<name>/site.yaml -> Google Drive folder (one RGB orthomosaic per flight)
   |  daily, and whenever sites/ changes: .github/workflows/process-flights.yml
   v
discover new flights -> download -> reproject to UTM if needed -> process (10 cm)
   -> young plants (3 cm) -> larger trees (10 cm) -> app layers
   |
results/<name>/<YYYY-MM>/  summary.json, footprint, display image, cover, trees.csv, seedlings.csv
results/<name>/site_boundary.geojson, flights.json, site.json
   |  weekly, and after each drone run: .github/workflows/satellite.yml
   v
Sentinel-2 NDVI map at each flight date (<YYYY-MM>/s2_ndvi.tif) and every dry season
(satellite/<YYYY-12>/s2_ndvi.tif; satellite-only sites are prepared first), NDVI series (s2_ndvi.csv),
tree height before planting (meta_chm.tif, meta_treetops.csv)
   |
app/streamlit_app.py  (Streamlit Community Cloud)
```

Adding a flight to an existing site: put the orthomosaic (GeoTIFF, RGB) in the site's Drive folder, with the
month and year in the folder or file name (for example `March_2027/ortho.tif` or `2027-03_awba.tif`). For a
file whose name has no date, add it under `imagery: dates:` in `site.yaml` (for example
`Awba_dam.tif: 2026-12`). Images in latitude and longitude are converted to UTM automatically. The next daily
run processes the flight. To run at once: GitHub -> Actions -> process flights -> Run workflow (tick
"Reprocess" to redo every flight).

Which flights the app shows is set by `flights:` in `site.yaml` (all flights when absent); results of other
flights are kept.

Full-resolution (10 cm) products of each run can be downloaded from that run's page for 30 days.

## Run the app locally

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Deploy the app (Streamlit Community Cloud, free)

1. Go to share.streamlit.io and sign in with GitHub.
2. Create app -> repository `Patriciashomide/PlantMore`, branch `main`, file `app/streamlit_app.py`.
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

- RGB camera: no near-infrared band, so NDVI comes from the satellite (10 m pixels: patches, not single trees).
- Tree and seedling counts are uncalibrated until compared with hand-counted plots; wet-season counts are not reliable.
- Species are not identified: an RGB camera cannot separate species reliably without labelled field examples.
- Plantable ground does not yet exclude roads, paths, buildings or very recent planting rows.
- The drone elevation model is a surface model; ground level is estimated, so heights are approximate until a
  terrain model is added.

## Methods and references

Every DOI below was checked against Crossref (none retracted or corrected as of Dec 2026).

- Excess Green index: Woebbecke et al. 1995, https://doi.org/10.13031/2013.27838; Meyer & Neto 2008, https://doi.org/10.1016/j.compag.2008.03.009
- VARI: Gitelson et al. 2002, https://doi.org/10.1016/S0034-4257%2801%2900289-9
- Tree crowns (DeepForest): Weinstein et al. 2019, https://doi.org/10.3390/rs11111309; Weinstein et al. 2020, https://doi.org/10.1111/2041-210X.13472
- Seedlings from drone RGB: Buters et al. 2019, https://doi.org/10.3390/drones3030053
- NDVI: Tucker 1979, https://doi.org/10.1016/0034-4257%2879%2990013-0
- Sentinel-2: Drusch et al. 2012, https://doi.org/10.1016/j.rse.2011.11.026; scene classification (Sen2Cor): Main-Knorn et al. 2017, https://doi.org/10.1117/12.2278218
- Sentinel-2 offset from processing baseline 04.00: ESA, https://sentinel.esa.int/web/sentinel/technical-guides/sentinel-2-msi/level-2a-algorithms-products
- Accuracy assessment: Olofsson et al. 2014, https://doi.org/10.1016/j.rse.2014.02.015

The green threshold (ExG > 0.05), seedling size and shape limits, water rule and planner settings are fixed
parameters, stated in the app and the code; their accuracy is to be measured against field counts.
