# Grower Dashboard Project Information

## Project overview

This project builds a reusable grower-level **Row Crop Intelligence Dashboard** from local
farm runtime data. For any selected grower, it discovers every field across every farm,
calculates Sentinel-2 NDVI, growing-season weather, CDL crop context, and a SSURGO
survey-based soil index, then writes tidy CSV tables plus one interactive HTML dashboard. An optional static storyline export produces 150 dpi PNGs and an events JSON file
for a chosen field.

The workflow lives in `my-farm-advisor/eda/grower-dashboard/` and is routed from
`my-farm-advisor/eda/INDEX.md`. This file is the assignment/project summary; run instructions
and exact definitions are in `GUIDE.md`.

## Dataset description

Inputs are read from `${DATA_PIPELINE_DATA_ROOT}/data-pipeline` (default
`~/my-farm-advisor-runtime/data-pipeline`). Per field, the workflow expects:

- `field.json` and `boundary/field_boundary.geojson` (field geometry in EPSG:4326 or another
  readable CRS),
- `weather/daily_weather.csv` (daily weather columns including `date`, `T2M_MAX`, `T2M_MIN`,
  and `PRECTOTCORR`; `-999` marks missing values),
- `soil/ssurgo_soil_types.geojson` (SSURGO map-unit polygons with `mukey`),
- `satellite/sentinel/**` NDVI and SCL GeoTIFF pairs, plus raw red/nir band GeoTIFFs beside
  each NDVI file (`sentinel_YYYYMMDD_red_epsg4326.tif`, `sentinel_YYYYMMDD_nir_epsg4326.tif`)
  used for Sentinel-2 baseline 04.00 offset correction, and
- farm tables under `<farm>/derived/tables/`: `*_fields_soil.csv` and `*_YYYY_cdl.csv`.

Field identifiers are matched case-insensitively. Grower/farm/field metadata and optional
display names are read from the runtime JSON files. No network downloads or external API
calls are part of the workflow; the page itself loads D3, MapLibre, fonts and satellite tiles from the web when it is opened.

## Dashboard explanation

`dashboard.html` is one interactive page built with D3 (charts) and MapLibre (map). Picking a field or a season anywhere updates the map, timeline and details together.

1. **Fields** is the main screen: a searchable field list, a satellite map, a season timeline and a details panel. The map shows real NDVI pixels inside each field for any clear image date, the five-season pattern against the field's own average, or USDA drainage classes. The timeline plays through the season with rain and hot days below.
2. **Compare** draws two fields at the same scale and color range, with their numbers side by side.
3. **Seasons** shows peak NDVI for every field and year next to rain, heat and growing degree days.
4. **Soil** shows soil scores by part, drainage acres, and soil score against NDVI.
5. **Data** lists coverage for each field, methods and limits.

**Export** makes a printable field report, a GPX file of scouting points, and spreadsheets.

Missing values say so and are never shown as zero. The same run writes `field_summary.csv`, `field_year_metrics.csv` and `ndvi_scenes.csv`. Adding `--storyline-field` also writes `storylines/<FIELD>_<YEAR>.png` and an events file.

## Analytical interpretation

Results below are for iowa-grower (10 fields, 6,409 acres, Kossuth County, Iowa, 2021 to 2025), from the run on 2026-12-25.

- Patterns: May to September rain ranged from 357 mm in 2023 to 645 mm in 2024, an 81 percent difference. Average peak NDVI was lowest in 2024 (0.850), the wettest season, and highest in 2022 (0.897). Five seasons are too few to show that rain was the reason.
- Healthier or more at risk: ia-r5 had the highest average peak NDVI (0.897). ia-r2 (0.864) and ia-r10 (0.871) had the lowest. The range across fields is only 0.033, so these are fields to watch, not failing fields. The lowest single field-year was ia-r2 in 2023 (corn, 0.791), which was the driest season.
- Weak ground inside fields: about 53 of 6,409 acres were at least 5 percent below their own field's average NDVI in 3 or more of 5 seasons. ia-r6 (14.4 acres), ia-r3 (8.8) and ia-r7 (7.0) hold the most, so scouting starts there. Long, narrow strips (18.5 acres in ia-r7, ia-r10, ia-r5, ia-r4) were left out because they look like waterways, ditches or tracks. That is a judgment from their shape and should be checked in the field.
- Weak ground and drainage: 55 percent of weak ground is on poorly drained soil, which covers 59 percent of the same fields. The two are close, so poor drainage alone does not explain where the weak spots are.
- Soil: scores run from 86.8 (ia-r5) to 92.6 (ia-r10). Drainage is the weakest part in every field, at about 60 percent of its points, with ia-r4 lowest. The field with the highest soil score did not have high NDVI, and the correlation across the 10 fields is weak (r = -0.32).
- Decisions this can inform: scout the numbered weak spots starting with ia-r6, check tile drainage starting with ia-r4, and plan for both wet and dry seasons.
- Variables that mattered most: season rain changed far more between years than soil or NDVI did between fields, and drainage was the soil part that separated from the others.
- Data correction: NDVI files from 2022 on were too low because a Sentinel-2 offset was not removed. Uncorrected peaks for ia-r1 to ia-r3 fell from about 0.87 in 2021 to about 0.52 to 0.68 later. After correction, ia-r1 on 2024-07-12 read 0.84 against 0.83 from Landsat on the same date.

When interpreting results:

- Peak NDVI is a kept-scene field mean over Jun 1–Sep 15; cloud cover, scene count, and
  mixed pixels can affect comparisons.
- Sentinel-2 baseline 04.00 adds 1000 DN to all bands for scenes from 2022-01-25 onward, and
  the pipeline NDVI files did not subtract it. Where the red 1st percentile inside a field is
  ≥1000 DN, the workflow recomputes NDVI from the raw red/nir bands after subtracting 1000
  (with each band floored at 1); this correction is recorded in `ndvi_scenes.csv` alongside the
  uncorrected mean and raw files are never modified.
- Weather metrics describe observed season conditions (May 1–Sep 30; storyline Apr 15–Oct 15)
  and exclude `-999` missing values rather than treating them as zero.
- The soil score is a **class-project index from SSURGO survey values, not a lab soil test**.
  It is suitable for screening and comparison only; collect lab tests before fertility or pH
  decisions.
- Findings describe the selected grower's fields, not a random sample; no significance tests,
  causal claims, yield predictions, or next-crop forecasts are intended.

## AI usage note

AI assistance was used to build this project. OpenCode with DeepSeek V4.1 Flash Free wrote
the data loading, metrics, storyline images and first dashboard. Claude (AI assistant) planned the
work, found the Sentinel-2 offset problem, wrote the within-field analysis (`imagery.py`) and the
current interface (`template.html`), and ran the tests. The student remains responsible for
reviewing the final code and interpreting all generated results before submission.
