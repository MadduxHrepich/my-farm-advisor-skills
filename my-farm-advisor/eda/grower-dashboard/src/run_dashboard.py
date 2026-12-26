#!/usr/bin/env python3
"""Build the grower Row Crop Intelligence Dashboard.

Usage
-----
    python run_dashboard.py --grower iowa-grower
    python run_dashboard.py --grower iowa-grower --storyline-field ia-r1
    python run_dashboard.py --grower iowa-grower --out /path/inside/data-pipeline --dry-run

Runtime inputs are read from ``${DATA_PIPELINE_DATA_ROOT}/data-pipeline``
(default root ``~/my-farm-advisor-runtime``). Outputs default to
``.../growers/<grower>/derived/dashboard/`` and may not be outside the
data-pipeline folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import build_html
import load as load_mod
import storyline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a grower-level field dashboard from local runtime data."
    )
    parser.add_argument("--grower", required=True, help="Grower slug under data-pipeline/growers.")
    parser.add_argument(
        "--storyline-field",
        default=None,
        help="Field id (case-insensitive) for static storyline PNGs and events JSON.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output directory inside data-pipeline; defaults to "
        "data-pipeline/growers/<grower>/derived/dashboard.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned outputs and field count without writing anything.",
    )
    return parser.parse_args(argv)


def _dry_run(
    grower_slug: str,
    pipeline_dir: Path,
    out_dir: Path,
    storyline_field: str | None,
) -> int:
    grower_dir = pipeline_dir / "growers" / grower_slug
    if not grower_dir.is_dir():
        raise FileNotFoundError(f"Grower directory does not exist: {grower_dir}")
    farms_dir = grower_dir / "farms"
    field_dirs: list[Path] = []
    if farms_dir.is_dir():
        for farm_dir in sorted(path for path in farms_dir.iterdir() if path.is_dir()):
            fields_dir = farm_dir / "fields"
            if fields_dir.is_dir():
                field_dirs.extend(
                    sorted(path for path in fields_dir.iterdir() if path.is_dir())
                )
    if not field_dirs:
        raise FileNotFoundError(f"No field folders found for grower {grower_slug}")

    story_field_id = None
    if storyline_field:
        match = next(
            (path for path in field_dirs if path.name.lower() == storyline_field.strip().lower()),
            None,
        )
        if match is None:
            raise ValueError(f"Storyline field not found for grower {grower_slug}: {storyline_field}")
        story_field_id = match.name

    print("grower-dashboard dry run (no files will be written)")
    print(f"grower: {grower_slug}")
    print(f"fields: {len(field_dirs)} ({field_dirs[0].name} ... {field_dirs[-1].name})")
    print(f"output: {out_dir}")
    print("planned outputs:")
    for name in (
        "dashboard.html",
        "field_summary.csv",
        "field_year_metrics.csv",
        "ndvi_scenes.csv",
    ):
        print(f"  {name}")
    if story_field_id:
        print(f"  storylines/{story_field_id}_<YEAR>.png")
        print(f"  storylines/{story_field_id}_events.json")
    print(f"storyline field: {story_field_id or 'not requested'}")
    return 0


def _write_storylines(
    loaded: load_mod.LoadedGrower,
    out_dir: Path,
    field_id: str,
) -> list[Path]:
    field_record = loaded.field_by_id(field_id)
    if field_record is None:
        raise ValueError(f"Storyline field not found: {field_id}")
    story_dir = out_dir / "storylines"
    story_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    years_payload: dict[str, dict] = {}
    valid_years = load_mod.storyline_years_for(field_record, loaded.years)
    if not valid_years:
        raise ValueError(
            f"Storyline field {field_id!r} needs both weather data and at least one kept NDVI scene"
        )
    for year in valid_years:
        events = storyline.extract_season_events(
            field_record.weather, field_record.scenes, int(year)
        )
        captions = storyline.storyline_captions(
            field_record.weather, field_record.scenes, events, int(year)
        )
        crop_info = field_record.crop_by_year.get(int(year))
        crop_name = crop_info.get("crop_name") if crop_info else None
        png_path = story_dir / f"{field_record.field_id}_{year}.png"
        storyline.write_storyline_png(
            png_path,
            field_record.field_id,
            int(year),
            crop_name,
            field_record.weather,
            field_record.scenes,
            events,
            captions,
            dpi=150,
        )
        written.append(png_path)
        years_payload[str(int(year))] = {
            "year": int(year),
            "crop_name": crop_name,
            "png": png_path.name,
            "events": events,
            "captions": captions,
        }
    events_path = story_dir / f"{field_record.field_id}_events.json"
    storyline.write_events_json(
        events_path,
        field_record.field_id,
        years_payload,
    )
    written.append(events_path)
    return written


def run(args: argparse.Namespace) -> int:
    pipeline_dir = load_mod.resolve_pipeline_dir()
    out_candidate = (
        Path(args.out).expanduser()
        if args.out
        else load_mod.default_output_dir(pipeline_dir, args.grower)
    )
    out_dir = load_mod.ensure_inside_pipeline(out_candidate, pipeline_dir)

    if args.dry_run:
        return _dry_run(args.grower, pipeline_dir, out_dir, args.storyline_field)

    loaded = load_mod.load_grower(args.grower, pipeline_dir)
    html_path, payload = build_html.write_dashboard(
        loaded, out_dir, storyline_field=args.storyline_field
    )
    print(f"dashboard: {html_path}")
    print(
        f"fields: {len(loaded.fields)}  years: "
        f"{loaded.years[0] if loaded.years else 'none'}"
        f"{'–' + str(loaded.years[-1]) if len(loaded.years) > 1 else ''}"
        f"  storyline fields with NDVI: {len(payload['storylines']['field_ids'])}"
    )
    print(
        f"wrote field_summary.csv, field_year_metrics.csv, ndvi_scenes.csv "
        f"({len(loaded.scenes)} NDVI scene rows)"
    )
    if args.storyline_field:
        story_field_id = payload["storylines"]["default_field"]
        if not story_field_id:
            raise ValueError(
                f"Storyline field {args.storyline_field!r} has no kept NDVI scenes"
            )
        written = _write_storylines(loaded, out_dir, story_field_id)
        print(f"storylines: {len(written) - 1} PNG(s) and 1 events JSON under {out_dir / 'storylines'}")
    if loaded.warnings:
        print(f"warnings: {len(loaded.warnings)}")
        for message in loaded.warnings[:10]:
            print(f"  {message}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
