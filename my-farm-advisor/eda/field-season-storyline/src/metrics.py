"""Pure metric calculations for the field-season storyline.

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


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Soil index (class-project index from SSURGO survey values, not lab test)
# ---------------------------------------------------------------------------


