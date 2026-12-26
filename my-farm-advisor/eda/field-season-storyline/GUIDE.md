# Workflow: field-season-storyline

## Description

Answers one question for one field: what weather and crop growth patterns show up
in each season? It writes one image per year with four panels on a shared date
axis, plus a small JSON file of the detected events.

## Usage

```bash
export DATA_PIPELINE_DATA_ROOT="$HOME/my-farm-advisor-runtime"
"$DATA_PIPELINE_DATA_ROOT/data-pipeline/.venv/bin/python" \
  my-farm-advisor/eda/field-season-storyline/src/run_storyline.py \
  --grower <grower> --field <field> [--year YYYY] [--out <folder inside data-pipeline>]
```

Works for any field with a boundary, `weather/daily_weather.csv`, and Sentinel-2
NDVI files. Default output is
`data-pipeline/growers/<grower>/derived/storylines/`.

## How it works

1. Reads the crop for each year from the farm's CDL tables.
2. Averages Sentinel-2 NDVI inside the field boundary, using the cloud mask. An
   image is used only if at least 60 percent of the field is clear.
3. Corrects the Sentinel-2 processing offset in images from Jan 25, 2022 on.
4. Reads daily weather and calculates cumulative GDD.
5. Marks events and writes captions from the same values that are plotted.
6. Reports missing weather days and seasons with fewer than 5 clear images.

## Events

| Event | Rule |
|---|---|
| Heavy rain | the 2 wettest days with 25 mm or more |
| Heat | longest run of days with a high of 32°C or more |
| Dry spell | longest run of days under 1 mm, when 10 days or longer |
| Peak NDVI | highest field average, Jun 1 to Sep 15 |
| NDVI change | largest change between two images in a row, when 0.15 or more |

## Files

- `src/run_storyline.py`: command line entry point
- `src/load.py`: reads the inputs
- `src/metrics.py`: GDD and NDVI calculations
- `src/storyline.py`: events, captions and the image
- `src/tests/`: unit tests, run with `python -m unittest discover -s tests` from `src`
- `examples/ia-r1/output/`: images for the Assignment 3 field

## AI usage

OpenCode with DeepSeek V4.1 Flash Free wrote the original loading, metric and
image code. Claude found the Sentinel-2 offset problem, turned the code into this
standalone skill, and wrote the runner and docs. The student remains responsible
for reviewing the code and results before submission.
