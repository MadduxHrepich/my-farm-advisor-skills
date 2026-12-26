"""Pure metric calculations for the grower dashboard.

No file I/O, plotting, or network access lives here. Every function takes
already-loaded values (numpy arrays, pandas frames, plain records) so the tests
can exercise the definitions with synthetic data.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

# Sentinel-2 Scene Classification Layer classes dropped from NDVI means:
# 0 no data, 1 saturated/defective, 2 dark/shadow, 3 cloud shadow,
# 8 cloud medium probability, 9 cloud high probability, 10 thin cirrus,
# 11 snow/ice.
SCL_DROP_CLASSES = (0, 1, 2, 3, 8, 9, 10, 11)
MIN_CLEAR_PCT = 60.0

# Sentinel-2 processing baseline 04.00 (scenes on or after 2022-01-25) adds
# 1000 DN to every band. Raw pipeline NDVI files did not subtract it, so we
# recompute NDVI from the red/nir bands when the red 1st percentile inside the
# field is >= 1000.
SENTINEL_BASELINE_OFFSET = 1000.0
SENTINEL_OFFSET_START = date(2022, 1, 25)

WEATHER_MISSING_AT_OR_BELOW = -999.0
TMAX_CAP_C = 30.0
TMIN_FLOOR_C = 10.0
GDD_BASE_C = 10.0
HEAT_TMAX_C = 32.0
HEAVY_RAIN_MM = 25.0
DRY_RAIN_MM = 1.0

# Month/day season windows (inclusive).
SEASON_START = (5, 1)
SEASON_END = (9, 30)
PEAK_NDVI_START = (6, 1)
PEAK_NDVI_END = (9, 15)
STORY_START = (4, 15)
STORY_END = (10, 15)

DRAINAGE_FACTORS = {
    "well": 1.0,
    "moderately well": 0.9,
    "somewhat poorly": 0.7,
    "poorly": 0.5,
    "very poorly": 0.3,
}
DRAINAGE_OTHER_FACTOR = 0.4


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def clean_missing_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace <= -999 sentinels with NaN without mutating the caller's frame."""
    result = frame.copy()
    for column in result.columns:
        if column == "date":
            continue
        numeric = pd.to_numeric(result[column], errors="coerce")
        result[column] = numeric.where(numeric > WEATHER_MISSING_AT_OR_BELOW)
    return result


def date_window_mask(dates: pd.Series, start: tuple[int, int], end: tuple[int, int]) -> pd.Series:
    """Inclusive month/day mask; raises if the window is inverted."""
    if start > end:
        raise ValueError(f"Window start {start} must not be after end {end}")
    parsed = pd.to_datetime(dates, errors="coerce")
    months = parsed.dt.month.to_numpy()
    days = parsed.dt.day.to_numpy()
    mask = ((months > start[0]) | ((months == start[0]) & (days >= start[1]))) & (
        (months < end[0]) | ((months == end[0]) & (days <= end[1]))
    )
    return pd.Series(mask, index=dates.index)


def normalize_mukey(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"-?\d+\.0+", text):
        text = text.split(".")[0]
    return text


# ---------------------------------------------------------------------------
# Weather metrics
# ---------------------------------------------------------------------------


def daily_gdd(
    tmax: pd.Series,
    tmin: pd.Series,
    base: float = GDD_BASE_C,
    tmax_cap: float = TMAX_CAP_C,
    tmin_floor: float = TMIN_FLOOR_C,
) -> pd.Series:
    """Daily GDD: cap Tmax at 30 C, floor Tmin at 10 C, mean minus base 10 C."""
    tmax_s = pd.to_numeric(pd.Series(tmax), errors="coerce").astype(float)
    tmin_s = pd.to_numeric(pd.Series(tmin), errors="coerce").astype(float)
    adjusted_tmax = tmax_s.clip(upper=tmax_cap)
    adjusted_tmin = tmin_s.clip(lower=tmin_floor)
    mean = (adjusted_tmax + adjusted_tmin) / 2.0
    return (mean - base).clip(lower=0.0)


def _longest_run(mask: list[bool]) -> tuple[int, int, int]:
    """Return (run_length, start_index, end_index); end_index is -1 when empty."""
    best_len, best_start, best_end = 0, -1, -1
    cur_len, cur_start = 0, 0
    for index, flag in enumerate(mask):
        if flag:
            if cur_len == 0:
                cur_start = index
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start, best_end = cur_len, cur_start, index
        else:
            cur_len = 0
    return best_len, best_start, best_end


def weather_season_metrics(
    weather: pd.DataFrame,
    year: int,
    start: tuple[int, int] = SEASON_START,
    end: tuple[int, int] = SEASON_END,
) -> dict[str, Any]:
    """Season weather totals from a daily weather frame.

    The frame must have ``date`` plus ``T2M_MAX``, ``T2M_MIN`` and
    ``PRECTOTCORR`` already cleaned (missing values are NaN). Totals are None
    when no valid observations exist; they are never silently zero.
    """
    empty = {
        "season_rain_mm": None,
        "gdd_c": None,
        "heat_days_32c": None,
        "heavy_rain_days_25mm": None,
        "longest_dry_spell_days": None,
        "season_observed_days": 0,
    }
    if weather is None or len(weather) == 0:
        return empty
    frame = weather.copy()
    if "date" not in frame.columns:
        return empty
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.loc[frame["date"].notna() & (frame["date"].dt.year == int(year))]
    if frame.empty:
        return empty
    frame = frame.loc[date_window_mask(frame["date"], start, end)]
    if frame.empty:
        return empty
    frame = frame.drop_duplicates("date", keep="first").sort_values("date")

    for column in ("T2M_MAX", "T2M_MIN", "PRECTOTCORR"):
        if column not in frame.columns:
            frame[column] = np.nan

    rain = pd.to_numeric(frame["PRECTOTCORR"], errors="coerce")
    tmax = pd.to_numeric(frame["T2M_MAX"], errors="coerce")
    tmin = pd.to_numeric(frame["T2M_MIN"], errors="coerce")

    rain_valid = rain.notna()
    tmax_valid = tmax.notna()
    tmin_valid = tmin.notna()
    both_temp = tmax_valid & tmin_valid

    season_rain = float(rain[rain_valid].sum()) if rain_valid.any() else None
    gdd = daily_gdd(tmax, tmin)
    gdd_valid = gdd.notna() & both_temp
    gdd_total = float(gdd[gdd_valid].sum()) if gdd_valid.any() else None
    heat_days = int((tmax[tmax_valid] >= HEAT_TMAX_C).sum()) if tmax_valid.any() else None
    heavy_days = (
        int((rain[rain_valid] >= HEAVY_RAIN_MM).sum()) if rain_valid.any() else None
    )

    # Build a full calendar over the season so absent dates break dry spells.
    full_dates = pd.date_range(
        start=pd.Timestamp(year=int(year), month=start[0], day=start[1]),
        end=pd.Timestamp(year=int(year), month=end[0], day=end[1]),
        freq="D",
    )
    rain_by_date = pd.Series(rain.to_numpy(), index=frame["date"]).reindex(full_dates)
    dry_flags = [(not pd.isna(v)) and (float(v) < DRY_RAIN_MM) for v in rain_by_date]
    if rain_valid.any():
        longest_dry, _, _ = _longest_run(dry_flags)
    else:
        longest_dry = None

    return {
        "season_rain_mm": season_rain,
        "gdd_c": gdd_total,
        "heat_days_32c": heat_days,
        "heavy_rain_days_25mm": heavy_days,
        "longest_dry_spell_days": longest_dry,
        "season_observed_days": int(frame["date"].nunique()),
    }


def daily_season_series(
    weather: pd.DataFrame,
    year: int,
    start: tuple[int, int] = STORY_START,
    end: tuple[int, int] = STORY_END,
) -> pd.DataFrame:
    """Daily weather + cumulative GDD over an inclusive season window."""
    columns = [
        "date",
        "PRECTOTCORR",
        "T2M_MAX",
        "T2M_MIN",
        "gdd_c",
        "cumulative_gdd_c",
    ]
    if weather is None or len(weather) == 0 or "date" not in weather.columns:
        return pd.DataFrame(columns=columns)
    frame = weather.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.loc[frame["date"].notna() & (frame["date"].dt.year == int(year))]
    frame = frame.loc[date_window_mask(frame["date"], start, end)]
    frame = frame.drop_duplicates("date", keep="first").sort_values("date")
    if frame.empty:
        return pd.DataFrame(columns=columns)
    full_dates = pd.date_range(
        start=pd.Timestamp(year=int(year), month=start[0], day=start[1]),
        end=pd.Timestamp(year=int(year), month=end[0], day=end[1]),
        freq="D",
    )
    frame = frame.set_index("date").reindex(full_dates).rename_axis("date").reset_index()
    for column in ("PRECTOTCORR", "T2M_MAX", "T2M_MIN"):
        frame[column] = (
            pd.to_numeric(frame[column], errors="coerce") if column in frame.columns else np.nan
        )
    frame["gdd_c"] = daily_gdd(frame["T2M_MAX"], frame["T2M_MIN"])
    frame["cumulative_gdd_c"] = frame["gdd_c"].cumsum(skipna=True)
    first_valid = frame["gdd_c"].first_valid_index()
    if first_valid is not None:
        frame.loc[frame.index < first_valid, "cumulative_gdd_c"] = np.nan
    return frame[columns].reset_index(drop=True)


# ---------------------------------------------------------------------------
# NDVI metrics
# ---------------------------------------------------------------------------


def _scene_date_only(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(parsed):
        return None
    return parsed.date()


def sentinel_offset_applies(
    scene_date: Any,
    red: np.ndarray | list[float],
    field_mask: np.ndarray | list[bool] | None = None,
    threshold: float = SENTINEL_BASELINE_OFFSET,
) -> bool:
    """Return whether a scene needs the Sentinel-2 baseline 04.00 offset fix.

    The processing baseline added 1000 DN to every band for scenes on or after
    2022-01-25. We only apply the fix when the scene date reaches that baseline
    and the 1st percentile of red inside the field is at least 1000 DN (0 is
    treated as nodata).
    """
    parsed_date = _scene_date_only(scene_date)
    if parsed_date is None or parsed_date < SENTINEL_OFFSET_START:
        return False
    red_arr = np.asarray(red, dtype=float)
    if field_mask is None:
        mask = np.ones(red_arr.shape, dtype=bool)
    else:
        mask = np.asarray(field_mask, dtype=bool)
        if mask.shape != red_arr.shape:
            raise ValueError(f"Mask shape {mask.shape} != red shape {red_arr.shape}")
    ones = red_arr[mask & np.isfinite(red_arr) & (red_arr > 0)]
    if ones.size == 0:
        return False
    return bool(float(np.percentile(ones, 1.0)) >= float(threshold))


def offset_corrected_ndvi(
    red: np.ndarray | list[float],
    nir: np.ndarray | list[float],
    offset: float = SENTINEL_BASELINE_OFFSET,
) -> np.ndarray:
    """Compute NDVI from raw bands with the baseline 04.00 offset removed.

    Formula: (nir_adj - red_adj) / (nir_adj + red_adj), where each band has
    ``offset`` subtracted and is floored at 1. Non-finite or non-positive band
    values are treated as nodata and return NaN.
    """
    red_arr = np.asarray(red, dtype=float)
    nir_arr = np.asarray(nir, dtype=float)
    if red_arr.shape != nir_arr.shape:
        raise ValueError(f"Red shape {red_arr.shape} != NIR shape {nir_arr.shape}")
    valid = np.isfinite(red_arr) & np.isfinite(nir_arr) & (red_arr > 0) & (nir_arr > 0)
    red_adj = np.maximum(red_arr - float(offset), 1.0)
    nir_adj = np.maximum(nir_arr - float(offset), 1.0)
    denominator = nir_adj + red_adj
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir_adj - red_adj) / denominator
    return np.where(valid & np.isfinite(ndvi), ndvi, np.nan)


def ndvi_scene_stats(
    ndvi: np.ndarray,
    scl: np.ndarray,
    field_mask: np.ndarray,
    drop_classes: tuple[int, ...] = SCL_DROP_CLASSES,
    min_clear_pct: float = MIN_CLEAR_PCT,
    uncorrected_ndvi: np.ndarray | None = None,
) -> dict[str, Any]:
    """Field mean/std NDVI and clear percentage for one scene.

    Pixels are restricted to ``field_mask``; SCL classes in ``drop_classes`` are
    dropped. A scene is kept when at least ``min_clear_pct`` of field pixels
    are clear and have finite NDVI.
    """
    ndvi_arr = np.asarray(ndvi, dtype=float)
    scl_arr = np.asarray(scl)
    mask = np.asarray(field_mask, dtype=bool)
    if ndvi_arr.shape != mask.shape:
        raise ValueError(f"NDVI shape {ndvi_arr.shape} != mask shape {mask.shape}")
    if scl_arr.shape != ndvi_arr.shape:
        raise ValueError(f"SCL shape {scl_arr.shape} != NDVI shape {ndvi_arr.shape}")

    n_field = int(mask.sum())
    if n_field == 0:
        return {
            "n_field_pixels": 0,
            "n_clear_pixels": 0,
            "clear_pct": None,
            "mean_ndvi": None,
            "uncorrected_mean_ndvi": None,
            "std_ndvi": None,
            "kept": False,
        }

    scl_bad = np.isin(scl_arr, list(drop_classes))
    ndvi_valid = np.isfinite(ndvi_arr)
    clear = mask & (~scl_bad) & ndvi_valid
    n_clear = int(clear.sum())
    clear_pct = 100.0 * n_clear / n_field
    if n_clear == 0:
        mean_ndvi = None
        std_ndvi = None
    else:
        values = ndvi_arr[clear]
        mean_ndvi = float(np.mean(values))
        std_ndvi = float(np.std(values))

    uncorrected_mean = mean_ndvi
    if uncorrected_ndvi is not None:
        raw_ndvi = np.asarray(uncorrected_ndvi, dtype=float)
        if raw_ndvi.shape != ndvi_arr.shape:
            raise ValueError(
                f"Uncorrected NDVI shape {raw_ndvi.shape} != NDVI shape {ndvi_arr.shape}"
            )
        raw_values = raw_ndvi[clear & np.isfinite(raw_ndvi)]
        uncorrected_mean = float(np.mean(raw_values)) if raw_values.size else None

    kept = bool(clear_pct >= float(min_clear_pct) and mean_ndvi is not None)
    return {
        "n_field_pixels": n_field,
        "n_clear_pixels": n_clear,
        "clear_pct": float(clear_pct),
        "mean_ndvi": mean_ndvi,
        "uncorrected_mean_ndvi": uncorrected_mean,
        "std_ndvi": std_ndvi,
        "kept": kept,
    }


def peak_ndvi_from_scenes(
    scenes: pd.DataFrame,
    year: int,
    start: tuple[int, int] = PEAK_NDVI_START,
    end: tuple[int, int] = PEAK_NDVI_END,
) -> dict[str, Any]:
    """Maximum kept scene mean NDVI in the Jun 1 - Sep 15 window for a year."""
    empty = {
        "peak_ndvi": None,
        "peak_date": None,
        "peak_ndvi_sd": None,
        "peak_clear_pct": None,
        "peak_scene_count": 0,
    }
    if scenes is None or len(scenes) == 0:
        return empty
    frame = scenes.copy()
    if "kept" not in frame.columns or "date" not in frame.columns:
        return empty
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.loc[
        frame["date"].notna()
        & (frame["date"].dt.year == int(year))
        & frame["kept"].astype(bool)
    ]
    frame = frame.loc[date_window_mask(frame["date"], start, end)]
    frame = frame.loc[pd.to_numeric(frame["mean_ndvi"], errors="coerce").notna()]
    if frame.empty:
        return empty
    frame = frame.sort_values(["date"]).reset_index(drop=True)
    # idxmax returns first occurrence, so ties resolve to the earliest date.
    peak_index = frame["mean_ndvi"].astype(float).idxmax()
    row = frame.loc[peak_index]
    return {
        "peak_ndvi": float(row["mean_ndvi"]),
        "peak_date": pd.Timestamp(row["date"]).date().isoformat(),
        "peak_ndvi_sd": _to_float(row.get("std_ndvi")),
        "peak_clear_pct": _to_float(row.get("clear_pct")),
        "peak_scene_count": int(len(frame)),
    }


# ---------------------------------------------------------------------------
# Soil index (class-project index from SSURGO survey values, not lab test)
# ---------------------------------------------------------------------------


def organic_matter_part(om_pct: float | None, points: float = 30.0) -> float | None:
    value = _to_float(om_pct)
    if value is None:
        return None
    return float(np.clip((value - 1.0) / 3.0, 0.0, 1.0) * points)


def ph_part(ph: float | None, points: float = 25.0) -> float | None:
    value = _to_float(ph)
    if value is None:
        return None
    if 6.0 <= value <= 7.0:
        factor = 1.0
    elif 5.0 <= value < 6.0:
        factor = value - 5.0
    elif 7.0 < value <= 8.0:
        factor = 8.0 - value
    else:
        factor = 0.0
    return float(max(0.0, min(1.0, factor)) * points)


def awc_part(awc: float | None, points: float = 25.0) -> float | None:
    value = _to_float(awc)
    if value is None:
        return None
    return float(np.clip((value - 0.10) / 0.10, 0.0, 1.0) * points)


def drainage_factor(drainagecl: Any) -> float | None:
    if drainagecl is None:
        return None
    try:
        if pd.isna(drainagecl):
            return None
    except (TypeError, ValueError):
        pass
    text = str(drainagecl).strip().lower()
    if not text:
        return None
    if text.endswith(" drained"):
        text = text[: -len(" drained")]
    return float(DRAINAGE_FACTORS.get(text, DRAINAGE_OTHER_FACTOR))


def drainage_part(drainagecl: Any, points: float = 20.0) -> float | None:
    factor = drainage_factor(drainagecl)
    if factor is None:
        return None
    return float(points * factor)


def _weighted_average(pairs: list[tuple[float, float]]) -> float | None:
    valid = [(value, weight) for value, weight in pairs if _to_float(value) is not None and _to_float(weight) is not None and float(weight) > 0]
    if not valid:
        return None
    total_weight = sum(float(weight) for _, weight in valid)
    if total_weight <= 0:
        return None
    return float(sum(float(value) * float(weight) for value, weight in valid) / total_weight)


def compute_soil_score(
    horizon_rows: pd.DataFrame | list[dict[str, Any]],
    map_unit_areas: dict[str, float],
) -> dict[str, Any]:
    """Compute the 0-100 class-project soil index for the top 30 cm.

    Order: horizons are depth-weighted by overlap with 0-30 cm; components are
    weighted by ``comppct_r``; map units are weighted by polygon area in
    EPSG:5070 from the field's soil GeoJSON. This is a survey-based index, not
    a lab soil test.
    """
    empty = {
        "has_soil_data": False,
        "soil_score": None,
        "soil_om_part": None,
        "soil_ph_part": None,
        "soil_awc_part": None,
        "soil_drainage_part": None,
        "soil_om_pct": None,
        "soil_ph": None,
        "soil_awc": None,
        "soil_drainage_factor": None,
        "soil_map_units": 0,
        "soil_components": 0,
    }
    areas: dict[str, float] = {}
    for key, area in (map_unit_areas or {}).items():
        mukey = normalize_mukey(key)
        area_f = _to_float(area)
        if mukey is not None and area_f is not None and area_f > 0:
            areas[mukey] = areas.get(mukey, 0.0) + area_f
    if not areas:
        return empty
    if isinstance(horizon_rows, pd.DataFrame):
        rows = horizon_rows.to_dict("records")
    else:
        rows = list(horizon_rows or [])
    if not rows:
        return empty

    # Keep only rows whose map unit exists in the field's soil polygons.
    usable: list[dict[str, Any]] = []
    for row in rows:
        mukey = normalize_mukey(row.get("mukey"))
        if mukey is None or mukey not in areas:
            continue
        copied = dict(row)
        copied["_mukey"] = mukey
        comp = row.get("compname")
        try:
            if comp is None or pd.isna(comp):
                comp_text = "unknown"
            else:
                comp_text = str(comp).strip() or "unknown"
        except (TypeError, ValueError):
            comp_text = str(comp).strip() or "unknown"
        copied["_comp"] = comp_text
        usable.append(copied)
    if not usable:
        return empty

    # Components within each map unit.
    component_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in usable:
        component_groups.setdefault((row["_mukey"], row["_comp"]), []).append(row)

    map_unit_values: dict[str, dict[str, list[tuple[float, float]]]] = {}
    component_count = 0
    for (mukey, _comp), comp_rows in component_groups.items():
        comp_pct = None
        for row in comp_rows:
            value = _to_float(row.get("comppct_r"))
            if value is not None and value > 0:
                comp_pct = value
                break
        if comp_pct is None:
            continue
        component_count += 1
        depth_weighted = {
            "om": [],
            "ph": [],
            "awc": [],
        }
        for field_key, col in (
            ("om", "om_r"),
            ("ph", "ph1to1h2o_r"),
            ("awc", "awc_r"),
        ):
            pairs: list[tuple[float, float]] = []
            for row in comp_rows:
                top = _to_float(row.get("hzdept_r"))
                bottom = _to_float(row.get("hzdepb_r"))
                val = _to_float(row.get(col))
                if top is None or bottom is None or val is None:
                    continue
                overlap = max(0.0, min(30.0, bottom) - max(0.0, top))
                if overlap > 0:
                    pairs.append((val, overlap))
            weighted = _weighted_average(pairs)
            if weighted is not None:
                depth_weighted[field_key] = [(weighted, comp_pct)]
        drainage_cls = None
        for row in comp_rows:
            raw = row.get("drainagecl")
            try:
                if raw is not None and not pd.isna(raw) and str(raw).strip():
                    drainage_cls = raw
                    break
            except (TypeError, ValueError):
                continue
        d_factor = drainage_factor(drainage_cls)
        if d_factor is not None:
            depth_weighted["drainage"] = [(d_factor, comp_pct)]

        slot = map_unit_values.setdefault(
            mukey, {"om": [], "ph": [], "awc": [], "drainage": []}
        )
        for key in slot:
            slot[key].extend(depth_weighted.get(key, []))

    if not map_unit_values:
        return empty

    weighted_values: dict[str, float | None] = {}
    for key in ("om", "ph", "awc", "drainage"):
        unit_pairs: list[tuple[float, float]] = []
        for mukey, values in map_unit_values.items():
            unit_val = _weighted_average(values.get(key, []))
            if unit_val is not None:
                unit_pairs.append((unit_val, areas[mukey]))
        weighted_values[key] = _weighted_average(unit_pairs)

    om_points = organic_matter_part(weighted_values["om"])
    ph_points = ph_part(weighted_values["ph"])
    awc_points = awc_part(weighted_values["awc"])
    drain_points = (
        20.0 * weighted_values["drainage"]
        if weighted_values["drainage"] is not None
        else None
    )
    parts = [om_points, ph_points, awc_points, drain_points]
    total = float(sum(parts)) if all(part is not None for part in parts) else None
    return {
        "has_soil_data": bool(total is not None),
        "soil_score": total,
        "soil_om_part": om_points,
        "soil_ph_part": ph_points,
        "soil_awc_part": awc_points,
        "soil_drainage_part": drain_points,
        "soil_om_pct": weighted_values["om"],
        "soil_ph": weighted_values["ph"],
        "soil_awc": weighted_values["awc"],
        "soil_drainage_factor": weighted_values["drainage"],
        "soil_map_units": int(len(map_unit_values)),
        "soil_components": int(component_count),
    }


def pearson_r(
    x: list[float | None] | np.ndarray, y: list[float | None] | np.ndarray
) -> float | None:
    """Descriptive Pearson correlation over finite paired values (no inference).

    Returns ``None`` when fewer than two paired values are finite or when either
    variable has zero variance. This is a descriptive summary of the supplied
    fields only, not a significance test or evidence of cause.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"x shape {x_arr.shape} != y shape {y_arr.shape}")
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(valid.sum()) < 2:
        return None
    xv = x_arr[valid]
    yv = y_arr[valid]
    if float(np.std(xv)) == 0.0 or float(np.std(yv)) == 0.0:
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        r = float(np.corrcoef(xv, yv)[0, 1])
    return r if math.isfinite(r) else None
