"""Dashboard payload assembly and HTML/CSV writing for the grower dashboard."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import imagery
import load as load_mod
import metrics
import storyline


def _to_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, (pd.Timestamp,)):
        return None if pd.isna(value) else value.date().isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert numpy/pandas values and NaN/NaT into JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [sanitize_json_value(item) for item in value.tolist()]
    return _to_none(value)


def safe_json_dumps(payload: Any) -> str:
    """JSON for embedding in a <script> tag, escaping closing script sequences."""
    text = json.dumps(
        sanitize_json_value(payload),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return (
        text.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _mean(values: list[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return None
    out = float(sum(valid) / len(valid))
    return out if math.isfinite(out) else None


def _join_names(names: list[str], limit: int = 4) -> str:
    names = [str(name) for name in names if str(name)]
    if not names:
        return "none"
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f", and {len(names) - limit} more"


def _counted(count: int, singular: str, plural: str | None = None) -> str:
    """Write '1 field' or '3 fields' instead of 'field(s)'."""
    noun = singular if int(count) == 1 else (plural or singular + "s")
    return f"{int(count)} {noun}"


def _field_summary_records(loaded: load_mod.LoadedGrower) -> list[dict[str, Any]]:
    records = []
    for row in loaded.field_summary.to_dict("records"):
        records.append({key: _to_none(value) for key, value in row.items()})
    return records


def _safe_float(value: Any) -> float | None:
    result = _to_none(value)
    return float(result) if isinstance(result, (int, float)) else None


def _format_mean(values: list[float | None], digits: int, suffix: str = "") -> str:
    mean_value = _mean(values)
    if mean_value is None:
        return "No data"
    return f"{mean_value:.{digits}f}{suffix}"


def build_kpis(loaded: load_mod.LoadedGrower) -> list[dict[str, Any]]:
    summary = _field_summary_records(loaded)
    n_fields = len(loaded.fields)
    areas = [_safe_float(row["area_acres"]) for row in summary]
    valid_areas = [area for area in areas if area is not None]
    total_acres = sum(valid_areas) if valid_areas else None
    farm_count = len({item.farm_slug for item in loaded.fields})

    peak_values = [_safe_float(row["mean_peak_ndvi"]) for row in summary]
    n_peak = sum(1 for value in peak_values if value is not None)
    rain_values = [_safe_float(row["mean_season_rain"]) for row in summary]
    n_rain = sum(1 for value in rain_values if value is not None)
    soil_values = [_safe_float(row["soil_score"]) for row in summary]
    n_soil = sum(1 for value in soil_values if value is not None)

    def value_or_no_data(values: list[float | None], digits: int, suffix: str = "") -> str:
        mean_value = _mean(values)
        return "No data" if mean_value is None else f"{mean_value:.{digits}f}{suffix}"

    return [
        {
            "label": "Fields",
            "value": f"{n_fields}",
            "sub": f"across {_counted(farm_count, 'farm')}",
        },
        {
            "label": "Acres",
            "value": f"{total_acres:,.0f}" if total_acres is not None else "No data",
            "sub": (
                f"total of {_counted(len(valid_areas), 'field')}"
                if valid_areas
                else "no field areas"
            ),
        },
        {
            "label": "Mean peak NDVI",
            "value": value_or_no_data(peak_values, 3),
            "sub": (
                f"average of {_counted(n_peak, 'field')}, Jun 1 to Sep 15"
                if n_peak
                else "no fields with NDVI data"
            ),
        },
        {
            "label": "Mean season rain",
            "value": value_or_no_data(rain_values, 1, " mm"),
            "sub": (
                f"average of {_counted(n_rain, 'field')}, May to September"
                if n_rain
                else "no fields with weather data"
            ),
        },
        {
            "label": "Mean soil score",
            "value": value_or_no_data(soil_values, 1, "/100"),
            "sub": (
                f"average of {_counted(n_soil, 'field')}, SSURGO survey index"
                if n_soil
                else "no fields with soil data"
            ),
        },
    ]


def _crop_label(row: dict[str, Any]) -> str:
    crop = row.get("crop_name")
    if crop is None:
        return "No crop data"
    text = str(crop).strip()
    return text if text and text.lower() != "nan" else "No crop data"


def _weather_series_signature(weather: pd.DataFrame | None) -> tuple[Any, ...] | None:
    """Stable signature of a field's daily weather series for de-duplication."""
    if weather is None or len(weather) == 0 or "date" not in weather.columns:
        return None
    frame = weather.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.loc[frame["date"].notna()].sort_values("date")
    if frame.empty:
        return None
    columns = [
        column
        for column in ("date", "T2M_MAX", "T2M_MIN", "PRECTOTCORR")
        if column in frame.columns
    ]
    rows: list[tuple[Any, ...]] = []
    for _, row in frame[columns].iterrows():
        values: list[Any] = []
        for column in columns:
            value = row[column]
            if column == "date":
                values.append(pd.Timestamp(value).date().isoformat())
            elif pd.isna(value):
                values.append(None)
            else:
                values.append(round(float(value), 4))
        rows.append(tuple(values))
    return tuple(rows)


def _weather_series_summary(loaded: load_mod.LoadedGrower) -> tuple[int, int]:
    signatures: set[tuple[Any, ...]] = set()
    fields_with_weather = 0
    for item in loaded.fields:
        signature = _weather_series_signature(item.weather)
        if signature is None:
            continue
        fields_with_weather += 1
        signatures.add(signature)
    return len(signatures), fields_with_weather


def _year_weather_means(
    loaded: load_mod.LoadedGrower, section: str
) -> dict[int, tuple[float, int]]:
    """Mean per-field value by analysis year and count of fields with a value."""
    fy = loaded.field_year
    if fy is None or fy.empty or section not in fy.columns:
        return {}
    result: dict[int, tuple[float, int]] = {}
    for year in loaded.years:
        subset = fy.loc[fy["year"] == int(year)]
        if subset.empty:
            continue
        numeric = pd.to_numeric(subset[section], errors="coerce").dropna()
        if numeric.empty:
            continue
        result[int(year)] = (float(numeric.mean()), int(numeric.size))
    return result


def build_findings_and_actions(
    loaded: load_mod.LoadedGrower,
) -> tuple[list[dict[str, str]], list[str]]:
    """Farmer-facing findings (4-6, bold lead-in) and 3-4 suggested actions."""
    summary = _field_summary_records(loaded)
    n_fields = len(summary)
    findings: list[dict[str, str]] = []
    fy = loaded.field_year if loaded.field_year is not None else pd.DataFrame()

    # ---- 1. Wettest and driest grower seasons -----------------------------
    rain_by_year = _year_weather_means(loaded, "season_rain_mm")
    if len(rain_by_year) >= 2:
        wet_year = max(rain_by_year, key=lambda year: rain_by_year[year][0])
        dry_year = min(rain_by_year, key=lambda year: rain_by_year[year][0])
        wet_val = rain_by_year[wet_year][0]
        dry_val = rain_by_year[dry_year][0]
        if wet_val <= dry_val:
            text = (
                f"Across {len(rain_by_year)} seasons with weather data, May 1–Sep 30 rain "
                f"averaged {wet_val:.1f} mm per field every season, so there is no wetter or "
                "drier season to separate."
            )
        elif dry_val > 0:
            pct = (wet_val - dry_val) / dry_val * 100.0
            text = (
                f"{wet_year} was the wettest season, averaging {wet_val:.1f} mm of May 1–Sep 30 "
                f"rain per field, and {dry_year} was the driest at {dry_val:.1f} mm; the wettest "
                f"season had {pct:.0f}% more rain than the driest."
            )
        else:
            text = (
                f"{wet_year} was the wettest season, averaging {wet_val:.1f} mm of May 1–Sep 30 "
                f"rain per field, and {dry_year} was the driest at {dry_val:.1f} mm; a percent "
                "difference is not defined when the driest season is zero."
            )
    elif len(rain_by_year) == 1:
        only_year, (only_val, _) = next(iter(rain_by_year.items()))
        text = (
            f"Only one season has weather data ({only_year}: {only_val:.1f} mm May 1–Sep 30 "
            "rain per field), so no wet-versus-dry comparison is available."
        )
    else:
        text = "No season has weather data to compare wet and dry conditions."
    findings.append({"lead": "Wettest and driest seasons", "text": text})

    # ---- 2. Lowest and highest peak NDVI field-years ----------------------
    fy_ndvi = pd.DataFrame()
    if not fy.empty and "peak_ndvi" in fy.columns:
        candidate = fy.copy()
        candidate["_peak"] = pd.to_numeric(candidate["peak_ndvi"], errors="coerce")
        fy_ndvi = candidate.loc[candidate["_peak"].notna()]
    low_row = high_row = None
    if not fy_ndvi.empty:
        low_row = fy_ndvi.loc[fy_ndvi["_peak"].idxmin()]
        high_row = fy_ndvi.loc[fy_ndvi["_peak"].idxmax()]
        low_val = float(low_row["_peak"])
        high_val = float(high_row["_peak"])
        spread = high_val - low_val
        spread_word = "large" if spread >= 0.15 else "small"
        if low_row.name == high_row.name:
            if len(fy_ndvi) == 1:
                text = (
                    f"Only one field-year has a kept peak NDVI value ({low_row['field_id']} "
                    f"in {int(low_row['year'])}, {_crop_label(low_row.to_dict())}, at "
                    f"{low_val:.3f}), so there is no lowest-versus-highest spread to compare."
                )
            else:
                text = (
                    f"The lowest and highest peak NDVI field-years tied at {low_val:.3f} "
                    f"({low_row['field_id']} in {int(low_row['year'])}, "
                    f"{_crop_label(low_row.to_dict())}), so there is no spread to compare for "
                    "this grower."
                )
        else:
            text = (
                f"The lowest peak NDVI field-year was {low_row['field_id']} in "
                f"{int(low_row['year'])} ({_crop_label(low_row.to_dict())}) at {low_val:.3f}, and "
                f"the highest was {high_row['field_id']} in {int(high_row['year'])} "
                f"({_crop_label(high_row.to_dict())}) at {high_val:.3f}; that {spread:.3f} spread "
                f"is {spread_word} for this grower."
            )
    else:
        text = (
            "No field-year has a kept peak NDVI value (Jun 1–Sep 15) in a weather year, so "
            "lowest and highest field-years cannot be compared."
        )
    findings.append({"lead": "Lowest and highest peak NDVI", "text": text})

    # ---- 3. Largest within-field NDVI variability -------------------------
    variability_rows = [
        row
        for row in summary
        if _safe_float(row.get("mean_peak_ndvi_sd")) is not None
    ]
    most_variable = None
    if variability_rows:
        most_variable = max(
            variability_rows, key=lambda row: float(row["mean_peak_ndvi_sd"])
        )
        most_variability = float(most_variable["mean_peak_ndvi_sd"])
        text = (
            f"{most_variable['field_id']} had the largest within-field NDVI variability, with "
            f"a mean peak-scene standard deviation of {most_variability:.3f} across "
            f"{_counted(len(variability_rows), 'field')} with kept NDVI scenes."
        )
    else:
        text = (
            "No kept NDVI scenes are available to compare within-field NDVI variability "
            "across fields."
        )
    findings.append({"lead": "Most variable field", "text": text})

    # ---- 4. Weakest soil index part ---------------------------------------
    soil_rows = [
        row for row in summary if _safe_float(row.get("soil_score")) is not None
    ]
    soil_parts = [
        (
            "organic matter",
            "soil_om_part",
            30.0,
            "that points to lower survey organic-matter values.",
        ),
        (
            "pH",
            "soil_ph_part",
            25.0,
            "that reflects survey pH outside the full-credit 6.0–7.0 range.",
        ),
        (
            "available water capacity",
            "soil_awc_part",
            25.0,
            "that reflects lower survey water-holding capacity.",
        ),
        (
            "drainage",
            "soil_drainage_part",
            20.0,
            "that points to slower survey drainage classes and possible wet spots.",
        ),
    ]
    part_entries: list[dict[str, Any]] = []
    for part_name, part_key, maximum, meaning in soil_parts:
        scored = [
            (row["field_id"], _safe_float(row.get(part_key)))
            for row in soil_rows
            if _safe_float(row.get(part_key)) is not None
        ]
        if not scored:
            continue
        avg = sum(value for _, value in scored) / len(scored)
        part_entries.append(
            {
                "name": part_name,
                "max": maximum,
                "avg": avg,
                "pct": avg / maximum * 100.0,
                "meaning": meaning,
                "fields": sorted(scored, key=lambda item: item[1]),
            }
        )
    weakest_part = min(part_entries, key=lambda entry: entry["pct"]) if part_entries else None
    if soil_rows and weakest_part is not None:
        text = (
            f"Across {_counted(len(soil_rows), 'field')} with a complete soil score, "
            f"{weakest_part['name']} is the weakest part of the SSURGO soil index at "
            f"{weakest_part['pct']:.0f}% of its {weakest_part['max']:.0f}-point maximum "
            f"({weakest_part['avg']:.1f} points on average); {weakest_part['meaning']} "
            "This is a class-project survey index, not a lab soil test."
        )
    else:
        text = (
            "No field has a complete SSURGO soil index, so the weakest soil part cannot be "
            "identified; the index is a class-project survey index from survey values, not a "
            "lab soil test."
        )
    findings.append({"lead": "Weakest soil part", "text": text})

    # ---- 5. Hottest season and shared weather series ----------------------
    heat_by_year = _year_weather_means(loaded, "heat_days_32c")
    distinct_series, weather_field_count = _weather_series_summary(loaded)
    if weather_field_count:
        sharing_text = (
            "Fields in the same NASA POWER grid cell share identical weather; this grower has "
            f"{distinct_series} distinct weather series across "
            f"{_counted(weather_field_count, 'field')} with weather data."
        )
    else:
        sharing_text = (
            "Fields in the same NASA POWER grid cell share identical weather; no weather "
            "series were supplied (0 distinct weather series)."
        )
    if heat_by_year:
        hot_year = max(heat_by_year, key=lambda year: heat_by_year[year][0])
        hot_val, hot_count = heat_by_year[hot_year]
        text = (
            f"{hot_year} was the hottest season by days ≥32°C, averaging "
            f"{hot_val:.1f} such days per field across {_counted(hot_count, 'field')} with "
            f"temperature data (May 1–Sep 30). {sharing_text}"
        )
    else:
        text = (
            "No season has daily temperature data to compare days at or above 32°C. "
            f"{sharing_text}"
        )
    findings.append({"lead": "Hottest season and shared weather", "text": text})

    # ---- 5b. Season rain rank versus yearly mean peak NDVI ----------------
    ndvi_by_year = _year_weather_means(loaded, "peak_ndvi")
    if len(ndvi_by_year) >= 3:
        low_ndvi_year = min(ndvi_by_year, key=lambda year: ndvi_by_year[year][0])
        high_ndvi_year = max(ndvi_by_year, key=lambda year: ndvi_by_year[year][0])
        low_ndvi_val = ndvi_by_year[low_ndvi_year][0]
        high_ndvi_val = ndvi_by_year[high_ndvi_year][0]
        rain_order = sorted(
            rain_by_year,
            key=lambda year: (-rain_by_year[year][0], year),
        )
        rain_season_count = len(rain_order)

        def _rain_rank_text(year: int) -> str:
            if year not in rain_by_year or not rain_season_count:
                return "has no season rain value to rank"
            rank = rain_order.index(year) + 1
            season_text = _counted(rain_season_count, "season")
            if rain_season_count == 1 or rank == 1:
                return f"ranked the wettest of {season_text}"
            if rank == rain_season_count:
                return f"ranked the driest of {season_text}"
            if 10 <= rank % 100 <= 20:
                suffix = "th"
            else:
                suffix = {1: "st", 2: "nd", 3: "rd"}.get(rank % 10, "th")
            return f"ranked the {rank}{suffix} wettest of {season_text}"

        text = (
            f"{low_ndvi_year} had the lowest yearly mean peak NDVI across fields with a value "
            f"({low_ndvi_val:.3f}) and {_rain_rank_text(low_ndvi_year)} for May 1–Sep 30 rain; "
            f"{high_ndvi_year} had the highest ({high_ndvi_val:.3f}) and "
            f"{_rain_rank_text(high_ndvi_year)} for May 1–Sep 30 rain. This is a pattern in "
            f"{_counted(len(ndvi_by_year), 'season')}, not proof that rain was the reason."
        )
        findings.append({"lead": "Rain and crop greenness", "text": text})

    # ---- 6. Data coverage (one sentence) ----------------------------------
    soil_covered = len(soil_rows)
    ndvi_covered = sum(
        1 for row in summary if _safe_float(row.get("mean_peak_ndvi")) is not None
    )
    weather_covered = sum(1 for row in summary if bool(row.get("weather_present")))
    text = (
        f"The soil index is available for {soil_covered} of {_counted(n_fields, 'field')}, "
        f"peak NDVI for {ndvi_covered} of {n_fields}, and daily weather for "
        f"{weather_covered} of {n_fields}; missing values are shown as No data in the coverage "
        "table."
    )
    findings.append({"lead": "Data coverage", "text": text})

    # ---- Suggested actions (4 normally, plus a coverage action if inputs are missing) ----
    actions: list[str] = []
    first_field_names = [row["field_id"] for row in summary[:3]]

    # Action 1: weakest soil part or missing soil data.
    if soil_rows and weakest_part is not None:
        names = _join_names([field_id for field_id, _ in weakest_part["fields"][:3]])
        if weakest_part["name"] == "drainage":
            lowest_drainage_field = weakest_part["fields"][0][0]
            actions.append(
                "Survey classes place most soils in these fields in the somewhat poorly to "
                "poorly drained range, so check tile drainage and wet spots, starting with "
                f"{lowest_drainage_field}, which has the lowest drainage points."
            )
        elif weakest_part["name"] == "pH":
            actions.append(
                f"Order lab pH tests first for {names}, where pH is the weakest soil-index part, "
                "and use the SSURGO index only as a screening layer before lime or fertility "
                "decisions."
            )
        elif weakest_part["name"] == "organic matter":
            actions.append(
                f"Collect lab organic-matter tests first for {names}, where organic matter is the "
                "weakest soil-index part, and treat the SSURGO index as a screening layer before "
                "fertility decisions."
            )
        else:
            actions.append(
                f"Check irrigation and water-holding limits first in {names}, where available "
                "water capacity is the weakest soil-index part, and confirm with soil tests "
                "before decisions."
            )
    else:
        missing_soil = [
            row["field_id"]
            for row in summary
            if _safe_float(row.get("soil_score")) is None
        ][:3] or first_field_names
        actions.append(
            f"Get SSURGO soil polygons and horizon rows for {_join_names(missing_soil)} so the "
            "soil index can be scored; the index is a class-project survey index, not a lab "
            "soil test."
        )

    # Action 2: variability scouting or NDVI coverage.
    if most_variable is not None:
        actions.append(
            f"Scout and zone-sample {most_variable['field_id']} first, since it has the largest "
            "within-field NDVI variability "
            f"(mean peak-scene SD {float(most_variable['mean_peak_ndvi_sd']):.3f}), to see "
            "whether the pattern follows soil, drainage, or management zones."
        )
    else:
        missing_ndvi = [
            row["field_id"]
            for row in summary
            if _safe_float(row.get("mean_peak_ndvi")) is None
        ][:3] or first_field_names
        actions.append(
            f"Check Sentinel-2 scene availability and the ≥60% clear-field filter for "
            f"{_join_names(missing_ndvi)}, which show No data for peak NDVI, and collect "
            "imagery before comparing within-field variability."
        )

    # Action 3 (only when inputs are missing): collect missing data.
    missing_names: list[str] = []
    for row in summary:
        if (
            _safe_float(row.get("soil_score")) is None
            or _safe_float(row.get("mean_peak_ndvi")) is None
            or not bool(row.get("weather_present"))
        ):
            missing_names.append(row["field_id"])
    if missing_names:
        actions.append(
            f"Collect the missing soil, NDVI, or weather inputs for "
            f"{_join_names(missing_names)}, listed as No data in the coverage table, before "
            "comparing those fields with the rest of the farm."
        )

    # Action for fields at risk: up to 2 lowest mean peak NDVI fields.
    ndvi_entries = [
        (row["field_id"], _safe_float(row.get("mean_peak_ndvi")))
        for row in summary
        if _safe_float(row.get("mean_peak_ndvi")) is not None
    ]
    if ndvi_entries:
        ordered = sorted(ndvi_entries, key=lambda item: (item[1], item[0]))
        n_ndvi = len(ordered)
        values = [value for _, value in ordered]
        ndvi_range = max(values) - min(values)
        low_fields = ordered[:2]
        if len(low_fields) == 1:
            actions.append(
                f"Watch {low_fields[0][0]} first as a field at risk: it has the lowest mean "
                f"peak NDVI ({low_fields[0][1]:.3f}), and only one field has a value, so no "
                "across-field difference can be compared."
            )
        else:
            names_text = (
                f"{low_fields[0][0]} ({low_fields[0][1]:.3f}) and "
                f"{low_fields[1][0]} ({low_fields[1][1]:.3f})"
            )
            if ndvi_range < 0.05:
                actions.append(
                    f"Watch {names_text} first as fields at risk: they have the lowest mean "
                    f"peak NDVI, but the difference is small because the range across "
                    f"{_counted(n_ndvi, 'field')} is only {ndvi_range:.3f}."
                )
            else:
                actions.append(
                    f"Watch {names_text} first as fields at risk: they have the lowest mean "
                    f"peak NDVI, and the range across {_counted(n_ndvi, 'field')} is "
                    f"{ndvi_range:.3f}."
                )
    else:
        missing_ndvi_fields = [
            row["field_id"]
            for row in summary
            if _safe_float(row.get("mean_peak_ndvi")) is None
        ][:3] or first_field_names
        actions.append(
            "No field has a mean peak NDVI yet; check Sentinel-2 scene availability and the "
            f"≥60% clear-field filter for {_join_names(missing_ndvi_fields)} before setting "
            "field risk priorities."
        )

    # Seasonal gap action: plan for both drainage and dry-spell risk.
    if len(rain_by_year) >= 2:
        wet_year = max(rain_by_year, key=lambda year: rain_by_year[year][0])
        dry_year = min(rain_by_year, key=lambda year: rain_by_year[year][0])
        wet_val = rain_by_year[wet_year][0]
        dry_val = rain_by_year[dry_year][0]
        gap = wet_val - dry_val
        if gap > 0:
            actions.append(
                f"Plan for both drainage and dry-spell risk using the {gap:.1f} mm gap between "
                f"the wettest season ({wet_year}, {wet_val:.1f} mm) and the driest ({dry_year}, "
                f"{dry_val:.1f} mm) for May 1–Sep 30 grower rain: check wet-field drainage and "
                "conserve moisture for dry spells."
            )
        else:
            actions.append(
                f"Plan for both drainage and dry-spell risk: the wettest ({wet_year}, "
                f"{wet_val:.1f} mm) and driest ({dry_year}, {dry_val:.1f} mm) seasons had the "
                "same May 1–Sep 30 grower rain, so check wet-field drainage and conserve "
                "moisture for dry spells."
            )
    elif len(rain_by_year) == 1:
        only_year, (only_val, _) = next(iter(rain_by_year.items()))
        actions.append(
            f"Plan for both drainage and dry-spell risk: only {only_year} has weather data "
            f"({only_val:.1f} mm May 1–Sep 30 grower rain), so there is no wettest-versus-"
            "driest gap; check wet-field drainage and conserve moisture for dry spells."
        )
    else:
        missing_weather = [
            row["field_id"] for row in summary if not bool(row.get("weather_present"))
        ][:3] or first_field_names
        actions.append(
            f"Confirm daily weather tables and the -999 missing-value handling for "
            f"{_join_names(missing_weather)}; no weather season is available to plan for "
            "drainage and dry-spell risk."
        )

    return findings[:7], actions[:5]


def _map_colorscale(name: str) -> list[list[Any]]:
    scales = {
        "soil": [
            [0.0, "#f3f6e8"],
            [0.25, "#cfe3b0"],
            [0.5, "#8fc16a"],
            [0.75, "#4f8f3f"],
            [1.0, "#1f5a24"],
        ],
        "ndvi": [
            [0.0, "#f7f4e8"],
            [0.3, "#dce9b0"],
            [0.6, "#8cc65c"],
            [0.8, "#3d8f3a"],
            [1.0, "#0b5a22"],
        ],
        "rain": [
            [0.0, "#f7fbff"],
            [0.25, "#c6dbef"],
            [0.5, "#6baed6"],
            [0.75, "#2171b5"],
            [1.0, "#08306b"],
        ],
    }
    return scales[name]


_CROP_PALETTE = [
    "#4e79a7",
    "#f28e2b",
    "#e15759",
    "#76b7b2",
    "#59a14f",
    "#edc948",
    "#b07aa1",
    "#ff9da7",
    "#9c755f",
    "#bab0ac",
]


def _categorical_colorscale(colors: list[str]) -> list[list[Any]]:
    n = max(len(colors), 1)
    stops: list[list[Any]] = []
    for index, color in enumerate(colors):
        stops.append([index / n, color])
        stops.append([(index + 1) / n, color])
    return stops


def _continuous_range(values: list[float | None], fallback: tuple[float, float]) -> tuple[float, float, float | None, float | None]:
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return fallback[0], fallback[1], None, None
    low, high = min(valid), max(valid)
    if high <= low:
        pad = 1.0 if abs(low) > 1 else 0.1
        low, high = low - pad, high + pad
    return low, high, min(valid), max(valid)


def build_map_metrics(summary: list[dict[str, Any]], years: list[int]) -> dict[str, Any]:
    years_label = f"{min(years)}–{max(years)}" if years else "no years"
    five_year = len(years) == 5 and years == list(range(min(years), max(years) + 1))
    rain_title = (
        "5-year mean season rain (mm)"
        if five_year
        else f"Mean season rain (mm, {years_label})"
    )

    soil_values = [_safe_float(row.get("soil_score")) for row in summary]
    soil_low, soil_high = 0.0, 100.0
    peak_values = [_safe_float(row.get("latest_peak_ndvi")) for row in summary]
    peak_low, peak_high = 0.0, 1.0
    rain_values = [_safe_float(row.get("mean_season_rain")) for row in summary]
    rain_low, rain_high, _, _ = _continuous_range(rain_values, (0.0, 100.0))

    crops = sorted(
        {
            str(row.get("latest_crop"))
            for row in summary
            if row.get("latest_crop") not in (None, "", "nan", "None")
        }
    )
    crop_lookup = {crop: index for index, crop in enumerate(crops)}
    crop_colors = [
        _CROP_PALETTE[index % len(_CROP_PALETTE)] for index in range(len(crops))
    ]
    crop_values = [
        (crop_lookup[str(row["latest_crop"])] + 0.5)
        if row.get("latest_crop") in crop_lookup
        else None
        for row in summary
    ]
    crop_tickvals = [index + 0.5 for index in range(len(crops))]

    return {
        "soil_score": {
            "key": "soil_score",
            "label": "Soil score",
            "colorbar_title": "Soil index (0–100, SSURGO survey)",
            "values": soil_values,
            "zmin": soil_low,
            "zmax": soil_high,
            "colorscale": _map_colorscale("soil"),
            "categorical": False,
            "tickvals": None,
            "ticktext": None,
        },
        "latest_peak_ndvi": {
            "key": "latest_peak_ndvi",
            "label": "Latest-year peak NDVI",
            "colorbar_title": "Latest-year peak NDVI (unitless, Jun 1–Sep 15)",
            "values": peak_values,
            "zmin": peak_low,
            "zmax": peak_high,
            "colorscale": _map_colorscale("ndvi"),
            "categorical": False,
            "tickvals": None,
            "ticktext": None,
        },
        "mean_rain": {
            "key": "mean_rain",
            "label": rain_title,
            "colorbar_title": rain_title,
            "values": rain_values,
            "zmin": rain_low,
            "zmax": rain_high,
            "colorscale": _map_colorscale("rain"),
            "categorical": False,
            "tickvals": None,
            "ticktext": None,
        },
        "latest_crop": {
            "key": "latest_crop",
            "label": "Latest crop",
            "colorbar_title": "Latest CDL dominant crop",
            "values": crop_values,
            "zmin": 0,
            "zmax": max(len(crops), 1),
            "colorscale": _categorical_colorscale(crop_colors) if crops else [[0, "#dddddd"], [1, "#dddddd"]],
            "categorical": True,
            "tickvals": crop_tickvals,
            "ticktext": crops,
            "categories": crops,
        },
    }


def build_weather_series(
    loaded: load_mod.LoadedGrower, field_ids: list[str]
) -> dict[str, Any]:
    years = loaded.years
    fy = loaded.field_year
    fields_payload = []
    for field_id in field_ids:
        subset = fy.loc[fy["field_id"] == field_id] if not fy.empty else pd.DataFrame()
        by_year = {}
        if not subset.empty:
            for _, row in subset.iterrows():
                by_year[int(row["year"])] = row
        rain, gdd, heat, heavy, dry, observed = [], [], [], [], [], []
        for year in years:
            row = by_year.get(int(year))
            if row is None:
                rain.append(None)
                gdd.append(None)
                heat.append(None)
                heavy.append(None)
                dry.append(None)
                observed.append(None)
            else:
                rain.append(_safe_float(row.get("season_rain_mm")))
                gdd.append(_safe_float(row.get("gdd_c")))
                heat.append(_safe_float(row.get("heat_days_32c")))
                heavy.append(_safe_float(row.get("heavy_rain_days_25mm")))
                dry.append(_safe_float(row.get("longest_dry_spell_days")))
                observed.append(_safe_float(row.get("season_observed_days")))
        fields_payload.append(
            {
                "field_id": field_id,
                "rain": rain,
                "gdd": gdd,
                "heat_days": heat,
                "heavy_rain_days": heavy,
                "dry_spell": dry,
                "observed_days": observed,
            }
        )
    mean_rain = []
    mean_gdd = []
    for index in range(len(years)):
        mean_rain.append(_mean([item["rain"][index] for item in fields_payload]))
        mean_gdd.append(_mean([item["gdd"][index] for item in fields_payload]))
    return {
        "years": years,
        "fields": fields_payload,
        "mean_rain": mean_rain,
        "mean_gdd": mean_gdd,
    }


def build_storylines_payload(
    loaded: load_mod.LoadedGrower, preferred_field: str | None = None
) -> dict[str, Any]:
    eligible: list[tuple[load_mod.FieldRecord, list[int]]] = []
    for item in loaded.fields:
        valid_years = load_mod.storyline_years_for(item, loaded.years)
        if valid_years:
            eligible.append((item, valid_years))
    if not eligible:
        return {
            "fields": {},
            "field_ids": [],
            "default_field": None,
            "default_year": None,
        }
    chosen = None
    if preferred_field:
        preferred_lower = str(preferred_field).strip().lower()
        for item, _ in eligible:
            if item.field_id.lower() == preferred_lower:
                chosen = item
                break
        if chosen is None:
            available = ", ".join(item.field_id for item, _ in eligible)
            raise ValueError(
                f"Storyline field {preferred_field!r} needs both weather data and at least "
                f"one kept NDVI scene. Available storyline fields: {available}"
            )
    if chosen is None:
        chosen = eligible[0][0]

    fields_payload: dict[str, Any] = {}
    for item, valid_years in eligible:
        years_payload: dict[str, Any] = {}
        for year in valid_years:
            daily = metrics.daily_season_series(item.weather, int(year))
            if len(daily) > 0:
                weather_dates = [
                    pd.Timestamp(value).date().isoformat()
                    for value in daily["date"].tolist()
                ]
                rain = [_safe_float(value) for value in daily["PRECTOTCORR"].tolist()]
                tmax = [_safe_float(value) for value in daily["T2M_MAX"].tolist()]
                tmin = [_safe_float(value) for value in daily["T2M_MIN"].tolist()]
                cumulative = [
                    _safe_float(value) for value in daily["cumulative_gdd_c"].tolist()
                ]
            else:
                weather_dates, rain, tmax, tmin, cumulative = [], [], [], [], []

            ndvi_dates, ndvi_mean, ndvi_sd, ndvi_clear = [], [], [], []
            if len(item.scenes) > 0:
                scene_frame = item.scenes.copy()
                scene_frame["_parsed_date"] = pd.to_datetime(
                    scene_frame["date"], errors="coerce"
                )
                scene_frame = scene_frame.loc[
                    scene_frame["_parsed_date"].notna()
                    & (scene_frame["_parsed_date"].dt.year == int(year))
                    & scene_frame["kept"].astype(bool)
                ]
                if len(scene_frame) > 0:
                    scene_frame = scene_frame.loc[
                        metrics.date_window_mask(
                            scene_frame["_parsed_date"],
                            metrics.STORY_START,
                            metrics.STORY_END,
                        )
                    ].sort_values("_parsed_date")
                    for _, row in scene_frame.iterrows():
                        ndvi_dates.append(pd.Timestamp(row["_parsed_date"]).date().isoformat())
                        ndvi_mean.append(_safe_float(row.get("mean_ndvi")))
                        ndvi_sd.append(_safe_float(row.get("std_ndvi")))
                        ndvi_clear.append(_safe_float(row.get("clear_pct")))

            events = storyline.extract_season_events(item.weather, item.scenes, int(year))
            captions = storyline.storyline_captions(
                item.weather, item.scenes, events, int(year)
            )
            crop_info = item.crop_by_year.get(int(year))
            years_payload[str(int(year))] = {
                "year": int(year),
                "crop_name": crop_info.get("crop_name") if crop_info else None,
                "weather_dates": weather_dates,
                "rain": rain,
                "tmax": tmax,
                "tmin": tmin,
                "cumulative_gdd": cumulative,
                "ndvi_dates": ndvi_dates,
                "ndvi_mean": ndvi_mean,
                "ndvi_sd": ndvi_sd,
                "ndvi_clear_pct": ndvi_clear,
                "events": events,
                "captions": captions,
            }
        default_year = None
        for year in reversed(valid_years):
            year_data = years_payload.get(str(year), {})
            if year_data.get("ndvi_dates"):
                default_year = int(year)
                break
        if default_year is None and valid_years:
            default_year = int(valid_years[-1])
        fields_payload[item.field_id] = {
            "field_id": item.field_id,
            "display_name": item.display_name,
            "years": years_payload,
            "default_year": default_year,
        }

    default_year = None
    if chosen is not None:
        default_year = fields_payload[chosen.field_id]["default_year"]
    return {
        "fields": fields_payload,
        "field_ids": [item.field_id for item, _ in eligible],
        "default_field": chosen.field_id if chosen else None,
        "default_year": default_year,
    }


def _field_year_records(loaded: load_mod.LoadedGrower) -> list[dict[str, Any]]:
    columns = [
        "field_id",
        "year",
        "crop_name",
        "season_rain_mm",
        "gdd_c",
        "heat_days_32c",
        "heavy_rain_days_25mm",
        "longest_dry_spell_days",
        "season_observed_days",
        "peak_ndvi",
        "peak_date",
        "peak_ndvi_sd",
        "peak_clear_pct",
        "peak_scene_count",
        "kept_ndvi_scenes_year",
    ]
    frame = loaded.field_year
    if frame is None or frame.empty:
        return []
    present = [column for column in columns if column in frame.columns]
    return [
        {column: _to_none(row.get(column)) for column in present}
        for row in frame[present].to_dict("records")
    ]


_SOIL_PART_INSIGHT_SPECS = [
    ("Organic matter", "soil_om_part", 30.0),
    ("Available water", "soil_awc_part", 25.0),
    ("pH", "soil_ph_part", 25.0),
    ("Drainage", "soil_drainage_part", 20.0),
]


def choose_field_action(
    field_id: str,
    drainage_parts: dict[str, Any],
    variability_sds: dict[str, Any],
    mean_ndvis: dict[str, Any],
) -> dict[str, str]:
    """Choose a descriptive next step with the documented simple field rules."""
    fid = str(field_id)
    drainage = {
        str(key): float(value)
        for key, value in (drainage_parts or {}).items()
        if _safe_float(value) is not None
    }
    if fid in drainage:
        drainage_order = sorted(drainage, key=lambda key: (drainage[key], key))
        if drainage_order.index(fid) < 3:
            return {
                "code": "drainage",
                "text": "Check tile drainage and wet spots.",
            }

    variability = {
        str(key): float(value)
        for key, value in (variability_sds or {}).items()
        if _safe_float(value) is not None
    }
    if fid in variability:
        variability_order = sorted(
            variability, key=lambda key: (-variability[key], key)
        )
        if variability_order.index(fid) < 3:
            return {
                "code": "variability",
                "text": "Zone-sample to check within-field variability.",
            }

    ndvi = {
        str(key): float(value)
        for key, value in (mean_ndvis or {}).items()
        if _safe_float(value) is not None
    }
    if fid in ndvi:
        ndvi_order = sorted(ndvi, key=lambda key: (-ndvi[key], key))
        rank = ndvi_order.index(fid) + 1
        if rank > len(ndvi_order) - 2:
            return {"code": "ndvi", "text": "Scout first next season."}

    return {"code": "monitor", "text": "Keep the current plan and monitor."}


def field_actions(
    field_id: str,
    drainage_parts: dict[str, Any],
    variability_sds: dict[str, Any],
    mean_ndvis: dict[str, Any],
) -> list[str]:
    """Return every rule that applies to a field, at most two, in rule order."""
    picks = [
        choose_field_action(field_id, drainage_parts, {}, {}),
        choose_field_action(field_id, {}, variability_sds, {}),
        choose_field_action(field_id, {}, {}, mean_ndvis),
    ]
    texts = [pick["text"] for pick in picks if pick["code"] != "monitor"]
    return texts[:2] or ["Keep the current plan and monitor."]


def short_farm_actions(summary: list[dict[str, Any]]) -> list[str]:
    """One-line farm actions that name the field to start with."""
    actions = []
    drainage = [
        (value, str(row["field_id"]))
        for row in summary
        if (value := _safe_float(row.get("soil_drainage_part"))) is not None
    ]
    if drainage:
        actions.append(
            f"Check tile drainage and wet spots, starting with {min(drainage)[1]}."
        )
    spread = [
        (-value, str(row["field_id"]))
        for row in summary
        if (value := _safe_float(row.get("mean_peak_ndvi_sd"))) is not None
    ]
    if spread:
        actions.append(f"Zone-sample {min(spread)[1]}, the most variable field.")
    return actions


def build_field_insights(loaded: load_mod.LoadedGrower) -> dict[str, dict[str, Any]]:
    """Build plain-language insight panel content for every field in advance."""
    summary = _field_summary_records(loaded)
    ndvi_values = {
        str(row["field_id"]): _safe_float(row.get("mean_peak_ndvi"))
        for row in summary
    }
    variability_values = {
        str(row["field_id"]): _safe_float(row.get("mean_peak_ndvi_sd"))
        for row in summary
    }
    drainage_parts = {
        str(row["field_id"]): _safe_float(row.get("soil_drainage_part"))
        for row in summary
    }
    ndvi_order = sorted(
        [fid for fid, value in ndvi_values.items() if value is not None],
        key=lambda fid: (-ndvi_values[fid], fid),
    )
    variability_order = sorted(
        [fid for fid, value in variability_values.items() if value is not None],
        key=lambda fid: (-variability_values[fid], fid),
    )
    ndvi_rank = {fid: index + 1 for index, fid in enumerate(ndvi_order)}
    variability_rank = {
        fid: index + 1 for index, fid in enumerate(variability_order)
    }
    fy = loaded.field_year if loaded.field_year is not None else pd.DataFrame()

    insights: dict[str, dict[str, Any]] = {}
    for row in summary:
        fid = str(row["field_id"])
        display_name = str(row.get("display_name") or "").strip()
        title = (
            display_name
            if display_name and display_name.lower() != fid.lower()
            else fid
        )

        mean_ndvi = ndvi_values.get(fid)
        if mean_ndvi is not None and fid in ndvi_rank:
            headline = (
                f"Mean peak NDVI ranks {ndvi_rank[fid]} of "
                f"{_counted(len(ndvi_order), 'field')} with data "
                f"({mean_ndvi:.3f})."
            )
        else:
            headline = "No satellite data for a mean peak NDVI rank."

        facts: list[dict[str, str]] = []
        lowest_row = None
        lowest_value = None
        if not fy.empty and {"field_id", "year", "peak_ndvi"}.issubset(fy.columns):
            subsets = fy.loc[fy["field_id"].astype(str) == fid]
            candidates = []
            for _, record in subsets.iterrows():
                peak = _safe_float(record.get("peak_ndvi"))
                if peak is None:
                    continue
                try:
                    year_value = int(record.get("year"))
                except (TypeError, ValueError):
                    continue
                candidates.append((peak, year_value, record))
            if candidates:
                lowest_value, lowest_year, lowest_row = min(
                    candidates, key=lambda item: (item[0], item[1])
                )
                crop = _crop_label(lowest_row.to_dict())
                rain_value = _safe_float(lowest_row.get("season_rain_mm"))
                rain_text = (
                    f"{rain_value:.1f} mm rain"
                    if rain_value is not None
                    else "No weather data"
                )
                facts.append(
                    {
                        "label": "Lowest year",
                        "text": (
                            f"{lowest_year}: {crop}, {lowest_value:.3f} peak NDVI, "
                            f"{rain_text}."
                        ),
                    }
                )
            else:
                facts.append(
                    {"label": "Lowest year", "text": "No satellite data."}
                )
        else:
            facts.append({"label": "Lowest year", "text": "No satellite data."})

        soil_score = _safe_float(row.get("soil_score"))
        weakest = None
        if soil_score is not None:
            for part_name, part_key, maximum in _SOIL_PART_INSIGHT_SPECS:
                value = _safe_float(row.get(part_key))
                if value is None:
                    continue
                pct = value / maximum * 100.0
                entry = (pct, part_name, value, maximum)
                if weakest is None or entry[0] < weakest[0]:
                    weakest = entry
        if weakest is not None:
            pct, part_name, value, maximum = weakest
            soil_fact = (
                f"{part_name}: {value:.1f} of {maximum:.0f} points "
                f"({pct:.0f}%)."
            )
        else:
            soil_fact = "No soil data."
        facts.append({"label": "Weakest soil part", "text": soil_fact})

        sd_value = variability_values.get(fid)
        if sd_value is not None and fid in variability_rank:
            variability_fact = (
                f"Ranks {variability_rank[fid]} of "
                f"{_counted(len(variability_order), 'field')} for within-field SD "
                f"({sd_value:.3f})."
            )
        else:
            variability_fact = "No satellite data."
        facts.append(
            {"label": "Variability rank", "text": variability_fact}
        )

        action = choose_field_action(
            fid, drainage_parts, variability_values, ndvi_values
        )
        insights[fid] = {
            "field_id": fid,
            "title": title,
            "headline": headline,
            "facts": facts,
            "actions": field_actions(
                fid, drainage_parts, variability_values, ndvi_values
            ),
            "action_code": action["code"],
        }
    return insights


def build_farm_insight(
    findings: list[dict[str, str]],
    actions: list[str],
    short_actions: list[str] | None = None,
) -> dict[str, Any]:
    """Short farm-level facts from existing findings and the top two actions."""
    by_lead = {finding.get("lead"): finding for finding in findings}
    specs = [
        ("Wettest and driest", "Wettest and driest seasons"),
        ("Rain and crop greenness", "Rain and crop greenness"),
        ("Weakest soil part", "Weakest soil part"),
    ]
    facts = []
    for label, lead in specs:
        finding = by_lead.get(lead)
        if finding is not None:
            text = finding.get("text", "")
        elif lead == "Rain and crop greenness":
            text = "Needs at least 3 seasons with rain and NDVI."
        elif lead == "Weakest soil part":
            text = "No soil data."
        else:
            text = "No weather data."
        facts.append({"label": label, "text": text})
    return {"facts": facts, "actions": list((short_actions or actions)[:2])}


def build_payload(
    loaded: load_mod.LoadedGrower, storyline_field: str | None = None
) -> dict[str, Any]:
    summary = _field_summary_records(loaded)
    field_ids = [item.field_id for item in loaded.fields]
    summary_by_id = {row["field_id"]: row for row in summary}

    fields_payload = []
    geojson_features = []
    for item in loaded.fields:
        row = summary_by_id.get(item.field_id, {})
        fields_payload.append(
            {
                "field_id": item.field_id,
                "display_name": item.display_name,
                "farm": item.farm_slug,
                "county": item.county,
                "state": item.state,
                "area_acres": _safe_float(item.area_acres),
                "centroid": (
                    [item.centroid_lon, item.centroid_lat]
                    if item.centroid_lon is not None and item.centroid_lat is not None
                    else None
                ),
                "has_soil_data": bool(row.get("has_soil_data")),
                "soil_score": _safe_float(row.get("soil_score")),
                "soil_parts": {
                    "organic_matter": _safe_float(row.get("soil_om_part")),
                    "ph": _safe_float(row.get("soil_ph_part")),
                    "available_water": _safe_float(row.get("soil_awc_part")),
                    "drainage": _safe_float(row.get("soil_drainage_part")),
                },
                "mean_peak_ndvi": _safe_float(row.get("mean_peak_ndvi")),
                "mean_peak_ndvi_sd": _safe_float(row.get("mean_peak_ndvi_sd")),
                "latest_peak_ndvi": _safe_float(row.get("latest_peak_ndvi")),
                "latest_peak_date": row.get("latest_peak_date"),
                "latest_peak_ndvi_sd": _safe_float(row.get("latest_peak_ndvi_sd")),
                "latest_peak_clear_pct": _safe_float(row.get("latest_peak_clear_pct")),
                "has_ndvi_input": bool(row.get("has_ndvi_input")),
                "ndvi_file_count": row.get("ndvi_file_count"),
                "kept_ndvi_scenes": _safe_float(row.get("kept_ndvi_scenes")),
                "latest_crop": row.get("latest_crop"),
                "latest_crop_year": row.get("latest_crop_year"),
                "mean_season_rain": _safe_float(row.get("mean_season_rain")),
                "weather_years": _safe_float(row.get("weather_years")),
                "mean_gdd": _safe_float(row.get("mean_gdd")),
                "weather_days": row.get("weather_days"),
                "weather_present": bool(row.get("weather_present")),
            }
        )
        if item.geometry_geojson is not None:
            geojson_features.append(
                {
                    "type": "Feature",
                    "id": item.field_id,
                    "properties": {
                        "field_id": item.field_id,
                        "display_name": item.display_name,
                    },
                    "geometry": item.geometry_geojson,
                }
            )

    geojson = {"type": "FeatureCollection", "features": geojson_features}
    map_metrics = build_map_metrics(summary, loaded.years)

    ndvi_years = list(loaded.years)
    ndvi_fields_payload = []
    ndvi_missing_fields = [
        row["field_id"]
        for row in summary
        if _safe_float(row.get("mean_peak_ndvi")) is None
    ]
    if ndvi_years:
        for field_id in field_ids:
            subset = (
                loaded.field_year.loc[loaded.field_year["field_id"] == field_id]
                if not loaded.field_year.empty
                else pd.DataFrame()
            )
            by_year = {}
            if not subset.empty:
                for _, row in subset.iterrows():
                    by_year[int(row["year"])] = row
            values = []
            custom_rows = []
            for year in ndvi_years:
                row = by_year.get(int(year))
                if row is None or _safe_float(row.get("peak_ndvi")) is None:
                    values.append(None)
                    custom_rows.append([None, None, None, None])
                    continue
                crop = row.get("crop_name")
                crop_text = (
                    str(crop)
                    if crop is not None and not (isinstance(crop, float) and math.isnan(crop))
                    else "No crop data"
                )
                values.append(_safe_float(row.get("peak_ndvi")))
                custom_rows.append(
                    [
                        crop_text,
                        str(row.get("peak_date"))
                        if row.get("peak_date") is not None
                        else "No data",
                        _safe_float(row.get("peak_clear_pct")),
                        _safe_float(row.get("peak_ndvi_sd")),
                    ]
                )
            if any(value is not None for value in values):
                ndvi_fields_payload.append(
                    {
                        "field_id": field_id,
                        "values": values,
                        "customdata": custom_rows,
                    }
                )
    ndvi_series_payload = {
        "years": ndvi_years,
        "fields": ndvi_fields_payload,
        "missing_fields": ndvi_missing_fields,
    }

    scatter_points = []
    for row in summary:
        soil = _safe_float(row.get("soil_score"))
        ndvi = _safe_float(row.get("mean_peak_ndvi"))
        if soil is None or ndvi is None:
            continue
        scatter_points.append(
            {
                "field_id": row["field_id"],
                "soil_score": soil,
                "mean_peak_ndvi": ndvi,
                "mean_peak_ndvi_sd": _safe_float(row.get("mean_peak_ndvi_sd")),
                "area_acres": _safe_float(row.get("area_acres")),
                "latest_crop": row.get("latest_crop"),
                "kept_ndvi_scenes": _safe_float(row.get("kept_ndvi_scenes")),
            }
        )

    scatter_stats = {
        "n": len(scatter_points),
        "pearson_r": metrics.pearson_r(
            [point["soil_score"] for point in scatter_points],
            [point["mean_peak_ndvi"] for point in scatter_points],
        ),
    }

    soil_stacked_fields = []
    soil_nodata_fields = []
    for row in summary:
        parts = [
            _safe_float(row.get("soil_om_part")),
            _safe_float(row.get("soil_ph_part")),
            _safe_float(row.get("soil_awc_part")),
            _safe_float(row.get("soil_drainage_part")),
        ]
        score = _safe_float(row.get("soil_score"))
        if score is None:
            soil_nodata_fields.append(row["field_id"])
            parts = [None, None, None, None]
        soil_stacked_fields.append(
            {
                "field_id": row["field_id"],
                "organic_matter": parts[0],
                "ph": parts[1],
                "available_water": parts[2],
                "drainage": parts[3],
                "soil_score": _safe_float(row.get("soil_score")),
            }
        )

    coverage_rows = []
    for row in summary:
        kept = _safe_float(row.get("kept_ndvi_scenes"))
        weather_days = _safe_float(row.get("weather_days"))
        coverage_rows.append(
            {
                "field_id": row["field_id"],
                "display_name": row.get("display_name"),
                "farm": row.get("farm"),
                "area_acres": _safe_float(row.get("area_acres")),
                "soil_data": "Yes" if row.get("has_soil_data") else "No",
                "soil_score": _safe_float(row.get("soil_score")),
                "has_ndvi_input": bool(row.get("has_ndvi_input")),
                "kept_ndvi_scenes": int(kept) if kept is not None else None,
                "weather_present": bool(row.get("weather_present")),
                "weather_days": int(weather_days) if weather_days is not None else None,
            }
        )

    storylines_payload = build_storylines_payload(loaded, preferred_field=storyline_field)
    findings, actions = build_findings_and_actions(loaded)
    field_insights = build_field_insights(loaded)
    farm_insight = build_farm_insight(findings, actions, short_farm_actions(summary) or None)
    field_years_payload = _field_year_records(loaded)

    limits = [
        "Weak ground is any spot at least 5% below its own field average NDVI in 3 or more of 5 seasons, using the best clear image of each season. Edges within about 20 m of the boundary are left out, patches under half an acre are ignored, and long, narrow strips (often waterways or ditches) are counted separately. It shows where to look, not why the spot is weak.",
        "Soil drainage comes from the largest soil type in each USDA survey map unit, clipped to the field. Survey lines are approximate, so check them in the field.",
        "Soil score is a class-project index from SSURGO survey values, not a lab soil test; missing soil polygons or matching horizon rows appear as No data.",
        "NDVI field means use kept Sentinel-2 scenes only (≥60% of field pixels clear after dropping SCL classes 0, 1, 2, 3, 8, 9, 10, 11); peak NDVI is the maximum kept scene in Jun 1–Sep 15. Fields without NDVI are No data, never zero.",
        "Sentinel-2 processing baseline 04.00 (scenes on/after 2022-01-25) adds 1000 DN to every band. When the red 1st percentile inside the field is ≥1000 DN, NDVI is recomputed from the red/nir bands as (NIR−1000 − (Red−1000)) / ((NIR−1000)+(Red−1000)) with band−1000 floored at 1; scenes needing correction with missing bands are dropped with a warning. Raw files are never modified.",
        "Charts, dropdowns, and storyline PNGs use only years with weather data; storyline exports also require at least one kept NDVI scene in that year. CDL-only years are excluded from charts and the header years.",
        "Weather totals use May 1–Sep 30; the storyline uses Apr 15–Oct 15. Values of -999 are treated as missing and excluded from totals; no valid day is shown as No data.",
        "Crop labels are the CDL row with the largest pct per field-year; they describe mapped crop class, not management intent or a forecast.",
        "Scatter Pearson r describes these fields only and is not proof of cause.",
        "Results describe this grower's fields and are not a random sample; no significance tests, causal claims, next-crop prediction, or yield estimates are made.",
        "Fields in the same NASA POWER grid cell share identical weather; repeated weather lines are not independent field observations.",
        "Storyline events and captions describe observed dates and values; cloud gaps, scene counts, and missing weather days limit interpretation.",
        "Coverage varies by field; review the data coverage table and No data labels before comparing fields.",
    ]

    payload = {
        "meta": {
            "grower_slug": loaded.grower_slug,
            "grower_name": loaded.grower_name,
            "years": loaded.years,
            "latest_year": loaded.latest_year,
        },
        "kpis": build_kpis(loaded),
        "findings": findings,
        "actions": actions,
        "insights": {
            "farm": farm_insight,
            "fields": field_insights,
        },
        "field_years": field_years_payload,
        "fields": fields_payload,
        "geojson": geojson,
        "imagery": imagery.build_imagery(loaded),
        "map_metrics": map_metrics,
        "ndvi_series": ndvi_series_payload,
        "scatter_points": scatter_points,
        "scatter_stats": scatter_stats,
        "weather_series": build_weather_series(loaded, field_ids),
        "soil_stacked": {
            "fields": soil_stacked_fields,
            "nodata_fields": soil_nodata_fields,
        },
        "storylines": storylines_payload,
        "coverage": coverage_rows,
        "limits": limits,
    }
    return payload


def render_html(payload: dict[str, Any]) -> str:
    template_path = Path(__file__).with_name("template.html")
    template = template_path.read_text(encoding="utf-8")
    json_text = safe_json_dumps(payload)
    return template.replace("__DASHBOARD_DATA_JSON__", json_text)


def write_csvs(loaded: load_mod.LoadedGrower, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, frame in (
        ("field_summary.csv", loaded.field_summary),
        ("field_year_metrics.csv", loaded.field_year),
        ("ndvi_scenes.csv", loaded.scenes),
    ):
        path = out_dir / name
        frame.to_csv(path, index=False, na_rep="", float_format="%.4f")
        written.append(path)
    return written


def write_dashboard(
    loaded: load_mod.LoadedGrower,
    out_dir: Path,
    storyline_field: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload(loaded, storyline_field=storyline_field)
    html = render_html(payload)
    html_path = out_dir / "dashboard.html"
    html_path.write_text(html, encoding="utf-8")
    write_csvs(loaded, out_dir)
    return html_path, payload
