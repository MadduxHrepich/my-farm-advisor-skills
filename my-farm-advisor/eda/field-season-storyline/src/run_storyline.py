"""Build one aligned field-season storyline image per year for one field.

Each image stacks four panels on one shared date axis (Apr 15 - Oct 15):
NDVI, daily rainfall, temperature extremes, and cumulative GDD. Inputs are read
only from the data-pipeline folder.

Examples:
    python run_storyline.py --grower iowa-grower --field ia-r1
    python run_storyline.py --grower iowa-grower --field ia-r1 --year 2023
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import load
import storyline

SEASON_START = (4, 15)
SEASON_END = (10, 15)
SPARSE_SCENES = 5


def find_field_dir(pipeline: Path, grower: str, field: str) -> Path:
    """Return the folder for a field id (case-insensitive)."""
    grower_dir = pipeline / "growers" / grower
    if not grower_dir.is_dir():
        raise FileNotFoundError(f"Grower directory does not exist: {grower_dir}")
    matches = [
        path
        for path in sorted(grower_dir.glob("farms/*/fields/*"))
        if path.is_dir() and path.name.lower() == field.strip().lower()
    ]
    if not matches:
        raise ValueError(f"Field {field!r} not found for grower {grower!r}")
    if len(matches) > 1:
        raise ValueError(f"Field {field!r} is in more than one farm of {grower!r}")
    return matches[0]


def coverage(weather: pd.DataFrame, scenes: pd.DataFrame, year: int) -> dict[str, int]:
    """Count missing weather days and usable NDVI scenes in the season window."""
    start = pd.Timestamp(year, *SEASON_START)
    end = pd.Timestamp(year, *SEASON_END)
    days = pd.to_datetime(weather["date"], errors="coerce").dt.normalize()
    have = set(days[days.between(start, end)])
    kept = scenes.loc[scenes["kept"].astype(bool)]
    dates = pd.to_datetime(kept["date"], errors="coerce")
    return {
        "season_days": (end - start).days + 1,
        "missing_weather_days": (end - start).days + 1 - len(have),
        "ndvi_scenes_used": int(dates.between(start, end).sum()),
    }


def build(grower: str, field: str, year: int | None, out: Path | None) -> list[Path]:
    """Write the images and the event summary; return the paths written."""
    pipeline = load.resolve_pipeline_dir()
    field_dir = find_field_dir(pipeline, grower, field)
    field_id = field_dir.name
    farm_dir = field_dir.parent.parent
    out_dir = load.ensure_inside_pipeline(
        out or load.default_output_dir(pipeline, grower), pipeline
    )

    boundary = load.load_boundary(field_dir / "boundary" / "field_boundary.geojson")
    if boundary is None:
        raise ValueError(f"{field_id}: boundary missing or empty")
    weather, weather_present, _ = load.load_weather(
        field_dir / "weather" / "daily_weather.csv"
    )
    if not weather_present:
        raise ValueError(f"{field_id}: weather/daily_weather.csv is missing or empty")
    scenes, warnings = load.process_ndvi_field(
        field_id, load.discover_ndvi_files(field_dir), boundary["geometry"]
    )
    for text in warnings:
        print(f"note: {text}")

    # The crop for each year comes only from the CDL tables.
    cdl = load.load_cdl_rows(farm_dir / "derived" / "tables", farm_dir.name)
    if not cdl.empty:
        cdl = cdl.loc[cdl["_field_key"] == field_id.lower()]
    crops = load.dominant_crops(cdl)

    years = sorted(load.weather_years_for(weather) & load.kept_ndvi_years_for(scenes))
    if year is not None:
        years = [value for value in years if value == year]
    if not years:
        wanted = f" for {year}" if year else ""
        raise ValueError(f"{field_id}: no season{wanted} has both weather and clear NDVI")

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    summary: dict[str, dict] = {}
    for season in years:
        crop = (crops.get(season) or {}).get("crop_name")
        events = storyline.extract_season_events(weather, scenes, season)
        captions = storyline.storyline_captions(weather, scenes, events, season)
        checks = coverage(weather, scenes, season)
        png = out_dir / f"{field_id}_{season}.png"
        storyline.write_storyline_png(
            png, field_id, season, crop, weather, scenes, events, captions, dpi=150
        )
        written.append(png)
        summary[str(season)] = {
            "year": season,
            "crop_name": crop,
            "png": png.name,
            "coverage": checks,
            "events": events,
            "captions": captions,
        }
        sparse = " (sparse NDVI)" if checks["ndvi_scenes_used"] < SPARSE_SCENES else ""
        print(
            f"{field_id} {season}: {crop or 'no CDL crop'}, "
            f"{checks['ndvi_scenes_used']} clear NDVI scenes{sparse}, "
            f"{checks['missing_weather_days']} missing weather days"
        )

    # A single-year run must not replace the full multi-year summary.
    suffix = f"_{year}" if year is not None else ""
    events_path = out_dir / f"{field_id}{suffix}_events.json"
    storyline.write_events_json(events_path, field_id, summary)
    written.append(events_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grower", required=True, help="Grower slug.")
    parser.add_argument("--field", required=True, help="Field id, any letter case.")
    parser.add_argument("--year", type=int, help="One year. Default: every usable year.")
    parser.add_argument(
        "--out", type=Path, help="Output folder inside data-pipeline."
    )
    args = parser.parse_args()
    try:
        written = build(args.grower, args.field, args.year, args.out)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {len(written)} files to {written[0].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
