# Landslide susceptibility along the A1 at Kadugannawa, Sri Lanka

This study assesses landslide susceptibility on the A1 (Colombo-Kandy road) between km 97 and km 100, and relates dated landslide events to rainfall. To provide enough landslides for training, the models are built for a wider window (7.15-7.38° N, 80.36-80.66° E, about 843 km²).

## Requirements

- Python 3 and the packages in `requirements.txt`
- Windows PowerShell for the two `.ps1` scripts
- An internet connection for the downloads

## Data

| Data | Source | Where it goes |
|---|---|---|
| Elevation | Copernicus GLO-30 surface model, resampled bilinearly to a 30 m grid (UTM zone 44N) | downloaded by `01` |
| Hourly rainfall | ERA5 (Hersbach et al., 2020) through Open-Meteo, at 7.25° N, 80.50° E, 1 January 1990 to 1 October 2026 | downloaded by `01` |
| Roads, waterways, water bodies, buildings, A1 route | OpenStreetMap, extracted December 2026 | downloaded by `run_overpass.ps1` using `queries/` |
| Landslide boundaries, Cyclone Ditwah | [ACCIMT (2025)](https://www.accimt.ac.lk/advancing-climate-resilience-through-geospatial-researchlandslides-mapping-ditwah-cyclone-2025/) | `data/landslides/` (you download it) |
| Dated events | Compiled from local news reports, an NBRO field note and the Disaster Management Centre (DMC) of Sri Lanka | `data/labels/events.csv` |

ACCIMT mapped the landslides from Sentinel-2 imagery acquired before (20 July to 20 November 2025) and after (30 November to 7 December 2025) the event.

The road query takes main roads only (motorway to tertiary).

The inventory can be `.shp`, `.geojson`, `.gpkg`, `.kml`, `.kmz`, or `.csv` with latitude and longitude columns.

`events.csv` needs the columns `date`, `latitude` and `longitude`. The file must exist, even if it only has the header row. Rows with coordinates are also added to the landslide samples used for training; the included file has none.

## Run

1. Put the inventory in `data/landslides/`.
2. From the project folder, run:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

This creates `.venv`, installs the packages, downloads the data and runs the scripts in this order:

| Script | What it does |
|---|---|
| `01_download_dem_rain.py` | Downloads the DEM and rainfall |
| `02_prepare_layers.py` | Builds the map layers and locates the road stretch |
| `03_terrain.py` | Computes 15 terrain, water, road and building predictors |
| `07_rainfall_trigger.py` | Summarises rainfall before each event. Trigger models need at least 15 event dates in 5 years; the included file has 2, so none are tested |
| `04_dataset.py` | Builds the landslide and non-landslide samples |
| `05_train.py` | Compares models with 5-fold spatial block cross-validation |
| `06_map.py` | Makes the susceptibility map and road profile |
| `08_figures.py` | Makes high-resolution maps |

Results are written to `outputs/`.

`run_all.ps1` only runs the OpenStreetMap download if `data/raw/roads.json` is missing. If another query fails, run `run_overpass.ps1` again.

## Settings (`config.py`)

| Setting | Meaning |
|---|---|
| `BBOX` | Modelling area (south, west, north, east). Keep the same numbers in `queries/`; the A1 road lines in `a1_route.overpassql` use a larger box that reaches Colombo |
| `CRS_M`, `RES` | Projected coordinate system (UTM 44N) and cell size in metres |
| `STRETCH_KM` | Road stretch of interest, km from Colombo |
| `KNOWN_KM_POST` | Optional `(lat, lon, km)` of a surveyed km post, to calibrate distances |
| `RAIN_LAT`, `RAIN_LON` | Rainfall point (Kadugannawa) |
| `RAIN_START`, `RAIN_END` | Rainfall period |
| `NEG_PER_POS` | Non-landslide samples per landslide |
| `NEG_MIN_DIST_M` | Minimum distance of non-landslide samples from mapped slides |
| `NEG_MIN_SLOPE` | Minimum slope in degrees for sampling |
| `BLOCK_M` | Spatial cross-validation block size in metres |
| `SEED` | Random seed |

## Notes

- The km positions are estimates unless `KNOWN_KM_POST` is set. Check the printed coordinates on a map.
- Susceptibility scores are relative rankings, not probabilities of failure.
- The study used OpenStreetMap data from December 2026. The data change over time, so a later download may give slightly different results.

## Credits

- Landslide data: Arthur C. Clarke Institute for Modern Technologies (ACCIMT), which asks users of the dataset to acknowledge it.
- Dated events: local news reports, the National Building Research Organisation (NBRO) and the Disaster Management Centre (DMC) of Sri Lanka.
- Map data: © OpenStreetMap contributors.
- Elevation: Copernicus GLO-30 DEM.
- Rainfall: Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999-2049. Accessed through Open-Meteo.
