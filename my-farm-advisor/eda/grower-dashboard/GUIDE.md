# Grower Dashboard Guide

## What it does

`run_dashboard.py` reads local runtime inputs for one grower and writes:

- one self-contained interactive `dashboard.html` (D3 and MapLibre load from a public CDN, map imagery from Esri),
- `field_summary.csv`, `field_year_metrics.csv`, and `ndvi_scenes.csv`,
- optional static storyline PNGs and events JSON when `--storyline-field` is passed.

It handles every field under every farm for the selected grower. Missing soil, NDVI, weather,
or crop values are shown as `No soil data`, `No satellite data`, `No weather data`, or
`No crop data`, never as zero.

## Quick start

```bash
export DATA_PIPELINE_DATA_ROOT=~/my-farm-advisor-runtime

cd my-farm-advisor/eda/grower-dashboard/src
"${DATA_PIPELINE_DATA_ROOT}/data-pipeline/.venv/bin/python" run_dashboard.py \
  --grower iowa-grower

# Optional static storyline for one field:
"${DATA_PIPELINE_DATA_ROOT}/data-pipeline/.venv/bin/python" run_dashboard.py \
  --grower iowa-grower --storyline-field ia-r1

# Preview planned outputs without writing:
"${DATA_PIPELINE_DATA_ROOT}/data-pipeline/.venv/bin/python" run_dashboard.py \
  --grower iowa-grower --dry-run
```

### CLI options

| Option | Meaning |
|---|---|
| `--grower SLUG` | Required grower folder under `data-pipeline/growers/`. |
| `--storyline-field ID` | Optional field id (case-insensitive) for static PNG/events output. |
| `--out DIR` | Optional output directory inside `data-pipeline`; default is `data-pipeline/growers/<grower>/derived/dashboard/`. Refused if it resolves outside `data-pipeline`. |
| `--dry-run` | Lightweight field discovery and planned-output printout; writes nothing. |

## Inputs

Resolved from `${DATA_PIPELINE_DATA_ROOT}` (default `~/my-farm-advisor-runtime`) under
`<root>/data-pipeline`:

- `growers/<grower>/grower.json` — optional grower display name.
- `growers/<grower>/farms/<farm>/fields/<field>/field.json` — optional field display name.
- `.../boundary/field_boundary.geojson` — field polygon (EPSG:4326 or any readable CRS).
- `.../weather/daily_weather.csv` — daily weather; missing sentinel values `-999` (and below)
  are treated as missing.
- `.../soil/ssurgo_soil_types.geojson` — SSURGO map-unit polygons with `mukey`.
- `.../satellite/sentinel/**` — Sentinel-2 NDVI + SCL GeoTIFF scene pairs. Beside
  each `sentinel_YYYYMMDD_ndvi.tif`, raw `sentinel_YYYYMMDD_red_epsg4326.tif` and
  `sentinel_YYYYMMDD_nir_epsg4326.tif` bands (uint16, 0 = nodata) are used for
  baseline 04.00 offset correction when present.
- `<farm>/derived/tables/*_fields_soil.csv` — SSURGO horizon/component rows.
- `<farm>/derived/tables/*_YYYY_cdl.csv` — CDL field-year crop composition.

Field-id joins are case-insensitive. No network access is performed and nothing is
downloaded.

## Metric definitions

- **NDVI:** for each Sentinel-2 scene, pixels inside the field boundary are used after
  dropping SCL classes `0, 1, 2, 3, 8, 9, 10, 11`; field mean and within-field SD are computed
  over finite clear pixels. A scene is kept when clear pixels are at least 60% of field
  pixels. Peak NDVI is the maximum kept scene mean for **Jun 1–Sep 15**, with the peak scene's
  SD and clear percentage carried alongside.
- **NDVI baseline 04.00 offset correction:** Sentinel-2 processing baseline 04.00 (scenes on
  or after **2022-01-25**) adds `1000` DN to every band, and the pipeline NDVI files did not
  subtract it. For a scene dated 2022-01-25 or later, the pipeline reads the
  `sentinel_YYYYMMDD_red_epsg4326.tif` band on the NDVI grid (nearest-neighbour reprojection if
  shapes differ; `0` = nodata). When the **1st percentile of red inside the field is ≥ 1000**,
  NDVI is recomputed from the red and nir bands as
  `(nir-1000 - (red-1000)) / ((nir-1000) + (red-1000))`, with each `band-1000` floored at `1`.
  Otherwise the NDVI file is used as supplied. A pre-2022 scene is always used unchanged. If a
  post-baseline scene needs correction but its red/nir band is missing, the scene is dropped
  and the reason is recorded in the run warnings. Raw raster files are never modified.
  `ndvi_scenes.csv` includes `offset_corrected` (boolean) and `ndvi_uncorrected_mean` alongside
  the corrected `mean_ndvi`.
- **Weak ground:** for each season the best clear image (Jun 1 to Sep 15) is divided by its own
  field average. A pixel is weak when it is below 0.95 in at least 60% of seasons, with a minimum
  of 3. Two pixels next to the boundary are left out, patches under 0.5 acre are dropped, and shapes
  more than 6 times the area of the widest circle inside them are reported as strips.
- **Drainage classes:** the largest component in each SSURGO map unit, clipped to the field.
- **Weather season:** **May 1–Sep 30**. Rain is the sum of `PRECTOTCORR` (mm); GDD is
  `max((min(Tmax, 30) + max(Tmin, 10)) / 2 - 10, 0)` summed daily; heat days are
  `Tmax ≥ 32°C`; heavy-rain days are `PRECTOTCORR ≥ 25 mm`; longest dry spell is the longest
  run of days with rain `< 1 mm`. Missing days remain missing and do not break or create zero
  values.
- **Storyline window:** **Apr 15–Oct 15** for daily weather and NDVI points. Events include
  the top two rain days `≥ 25 mm`, longest `Tmax ≥ 32°C` run, longest dry spell (`≥ 10`
  days reported), peak NDVI (Jun 1–Sep 15), and the largest absolute consecutive kept-NDVI
  change when `≥ 0.15`. Captions are fixed descriptive templates (3–5 lines).
- **Years:** charts, dropdowns, headers, and storyline PNGs use only years that have weather
  data. Storyline PNGs and the storyline year dropdown additionally require at least one kept
  NDVI scene in that year. CDL-only years are excluded from charts and the header subtitle.
- **Findings, insights, and field actions:** the backend still builds farmer-facing findings
  and actions for the grower. For every field, Python precomputes the field insight: mean peak NDVI rank among fields with
  data, lowest NDVI year with crop and rain, weakest soil part in points out of its maximum,
  within-field variability rank, and one descriptive action selected by simple rules. The rule
  order is: drainage points lowest on the farm or in the bottom 3 -> check tile drainage and
  wet spots; variability SD in the top 3 -> zone-sample; mean peak NDVI in the bottom 2 ->
  scout first next season; otherwise keep the current plan and monitor. All text is
  descriptive with pluralized counts and `≥`, with no causal claims.
- **Soil score (0–100):** a **class-project index from SSURGO survey values, not a lab soil
  test**. Top 30 cm horizons are depth-weighted by overlap with 0–30 cm, components are
  weighted by `comppct_r`, and map units are weighted by polygon area in EPSG:5070 from the
  field's soil GeoJSON. Parts: organic matter 30 points (linear 1–4%), pH 25 points (full at
  6.0–7.0, linear to 0 at 5.0/8.0), available water capacity 25 points (linear
  0.10–0.20), drainage 20 points (Well 1.0, Moderately well 0.9, Somewhat poorly 0.7, Poorly
  0.5, Very poorly 0.3, other classes 0.4). Missing parts make the total `No data`.

## Outputs

Default `<out>`:
`${DATA_PIPELINE_DATA_ROOT}/data-pipeline/growers/<grower>/derived/dashboard/`

```text
dashboard.html
field_summary.csv
field_year_metrics.csv
ndvi_scenes.csv
storylines/
  <FIELD>_<YEAR>.png          # optional, 150 dpi
  <FIELD>_events.json         # optional, events + captions by year
```

`dashboard.html` embeds the data and every field image. Its views are described in
`DASHBOARD_INFO.md`.

Only years with weather data appear in charts and year controls (storyline years also require
a kept NDVI scene); CDL-only years are excluded. The same run also writes `field_summary.csv`,
`field_year_metrics.csv`, and `ndvi_scenes.csv` beside the HTML (including
`offset_corrected` and `ndvi_uncorrected_mean`). Passing `--storyline-field` additionally
writes `storylines/<FIELD>_<YEAR>.png` at 150 dpi and `storylines/<FIELD>_events.json`.

## Tests and validation

From the repository root:

```bash
/home/coder/my-farm-advisor-runtime/data-pipeline/.venv/bin/python -m unittest \
  discover -s my-farm-advisor/eda/grower-dashboard/src/tests -v
./scripts/validate.sh
```

Unit tests use synthetic in-memory arrays and frames; they do not read runtime data or write
files. Any generated storyline PNGs should be checked with the five-point vision
review in `../../../CONTRIBUTING.md` before being treated as final.

## Guardrails

- Do not write outside `data-pipeline`; the CLI rejects outside `--out` paths.
- Do not treat the soil index as a lab analysis or fertility prescription.
- Do not add significance tests, causal claims, yield estimates, or crop forecasts.
- Do not commit runtime outputs, downloaded assets, or generated `data/` trees.
