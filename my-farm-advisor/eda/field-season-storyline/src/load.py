"""Input discovery and loading for the field-season storyline.

All runtime inputs are read from ``${DATA_PIPELINE_DATA_ROOT}/data-pipeline``.
This module never writes files and never downloads anything.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import field
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import reproject, transform_geom
from shapely.geometry import mapping

import metrics

ACRE_M2 = 4046.8564224
WEATHER_NUMERIC_COLUMNS = [
    "lat",
    "lon",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "RH2M",
    "WS10M",
]
SCENE_COLUMNS = [
    "field_id",
    "date",
    "year",
    "kept",
    "offset_corrected",
    "clear_pct",
    "mean_ndvi",
    "ndvi_uncorrected_mean",
    "std_ndvi",
    "n_field_pixels",
    "n_clear_pixels",
    "ndvi_file",
]


def resolve_pipeline_dir() -> Path:
    raw = os.environ.get("DATA_PIPELINE_DATA_ROOT", "~/my-farm-advisor-runtime")
    root = Path(raw).expanduser().resolve()
    pipeline = root / "data-pipeline"
    if not pipeline.exists():
        raise FileNotFoundError(
            f"DATA_PIPELINE_DATA_ROOT does not contain data-pipeline: {pipeline}"
        )
    return pipeline


def ensure_inside_pipeline(path: Path, pipeline_dir: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    allowed = Path(pipeline_dir).expanduser().resolve()
    if resolved != allowed and allowed not in resolved.parents:
        raise ValueError(
            f"Output directory must be inside the data-pipeline folder {allowed}; "
            f"got {resolved}"
        )
    return resolved


def default_output_dir(pipeline_dir: Path, grower_slug: str) -> Path:
    return pipeline_dir / "growers" / grower_slug / "derived" / "storylines"


# ---------------------------------------------------------------------------
# Grower / farm / field metadata
# ---------------------------------------------------------------------------


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def load_boundary(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    frame = gpd.read_file(path)
    if frame.empty or "geometry" not in frame.columns:
        return None
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:4326")
    geoms = [geom for geom in frame.geometry if geom is not None and not geom.is_empty]
    if not geoms:
        return None
    if hasattr(frame.geometry, "union_all"):
        geometry = frame.geometry.union_all()
    else:  # older geopandas
        geometry = frame.geometry.unary_union
    if geometry is None or geometry.is_empty:
        return None
    first = frame.iloc[0]
    county = _clean_text(first.get("county")) if "county" in frame.columns else ""
    state = _clean_text(first.get("state")) if "state" in frame.columns else ""
    area_acres: float | None = None
    if "area_acres" in frame.columns:
        raw = first.get("area_acres")
        try:
            value = float(raw)
            if math.isfinite(value) and value > 0:
                area_acres = value
        except (TypeError, ValueError):
            pass
    if area_acres is None:
        try:
            projected = gpd.GeoSeries([geometry], crs="EPSG:4326").to_crs("EPSG:5070")
            area_acres = float(projected.area.iloc[0]) / ACRE_M2
        except Exception:
            area_acres = None
    centroid = geometry.centroid
    return {
        "geometry": geometry,
        "geometry_geojson": mapping(geometry),
        "centroid_lon": float(centroid.x) if centroid is not None else None,
        "centroid_lat": float(centroid.y) if centroid is not None else None,
        "county": county,
        "state": state,
        "area_acres": area_acres,
    }


# ---------------------------------------------------------------------------
# Farm derived tables
# ---------------------------------------------------------------------------


def load_cdl_rows(tables_dir: Path, farm_slug: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if tables_dir.exists():
        for path in sorted(tables_dir.glob("*_cdl.csv")):
            match = re.search(r"_(\d{4})_cdl\.csv$", path.name)
            if not match:
                continue
            file_year = int(match.group(1))
            try:
                frame = pd.read_csv(path, encoding="utf-8-sig")
            except pd.errors.EmptyDataError:
                continue
            if frame.empty:
                continue
            if "field_id" not in frame.columns:
                raise ValueError(f"CDL table missing field_id: {path}")
            if "year" not in frame.columns:
                frame["year"] = file_year
            frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
            frame.loc[frame["year"].isna(), "year"] = file_year
            frame["year"] = frame["year"].astype(int)
            frame["_farm_slug"] = farm_slug
            frame["_field_key"] = frame["field_id"].astype(str).str.strip().str.lower()
            frames.append(frame)
    if not frames:
        return pd.DataFrame(
            columns=["field_id", "year", "crop_code", "crop_name", "pixel_count", "pct"]
        )
    return pd.concat(frames, ignore_index=True, sort=False)


def dominant_crops(cdl_rows: pd.DataFrame) -> dict[int, dict[str, Any]]:
    if cdl_rows.empty:
        return {}
    frame = cdl_rows.copy()
    frame["_pct"] = (
        pd.to_numeric(frame["pct"], errors="coerce") if "pct" in frame.columns else np.nan
    )
    frame["_pixel"] = (
        pd.to_numeric(frame["pixel_count"], errors="coerce")
        if "pixel_count" in frame.columns
        else np.nan
    )
    if "crop_name" in frame.columns:
        names = frame["crop_name"].astype(str)
    else:
        names = pd.Series([""] * len(frame), index=frame.index)
    if "crop_code" in frame.columns:
        fallback = frame["crop_code"].astype(str)
        names = names.where(~names.isin(["", "nan", "None"]), fallback)
    frame["_crop_name"] = names
    frame["_pct_sort"] = frame["_pct"].fillna(-1.0)
    frame["_pixel_sort"] = frame["_pixel"].fillna(-1.0)
    frame = frame.sort_values(
        ["year", "_pct_sort", "_pixel_sort", "_crop_name"],
        ascending=[True, False, False, True],
    )
    result: dict[int, dict[str, Any]] = {}
    for year, group in frame.groupby("year", sort=True):
        row = group.iloc[0]
        result[int(year)] = {
            "crop_name": str(row["_crop_name"]),
            "crop_code": _clean_text(row.get("crop_code")),
            "crop_pct": (
                float(row["_pct"]) if pd.notna(row.get("_pct")) else None
            ),
        }
    return result


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------


def load_weather(path: Path) -> tuple[pd.DataFrame, bool, int | None]:
    if not path.exists():
        return pd.DataFrame(columns=["date", "T2M_MAX", "T2M_MIN", "PRECTOTCORR"]), False, None
    frame = pd.read_csv(path)
    required = ["date", "T2M_MAX", "T2M_MIN", "PRECTOTCORR"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Weather table {path} missing columns: {missing}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in WEATHER_NUMERIC_COLUMNS:
        if column in frame.columns:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = numeric.where(numeric > metrics.WEATHER_MISSING_AT_OR_BELOW)
    for column in ("T2M_MAX", "T2M_MIN", "PRECTOTCORR"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.loc[frame["date"].notna()].copy()
    frame = frame.drop_duplicates("date", keep="first").sort_values("date").reset_index(drop=True)
    return frame, True, int(frame["date"].nunique())


# ---------------------------------------------------------------------------
# NDVI scenes
# ---------------------------------------------------------------------------


def _band_path_for(ndvi_path: Path, band: str) -> Path | None:
    """Find the red/nir band GeoTIFF that sits beside an NDVI file."""
    name = ndvi_path.name
    if "_ndvi.tif" in name:
        candidate = name.replace("_ndvi.tif", f"_{band}_epsg4326.tif")
    elif name.lower().endswith(".tif"):
        candidate = name[:-4] + f"_{band}_epsg4326.tif"
    else:
        candidate = name + f"_{band}_epsg4326.tif"
    path = ndvi_path.parent / candidate
    return path if path.exists() else None


def discover_ndvi_files(
    field_dir: Path,
) -> list[tuple[datetime, Path, Path | None, Path | None, Path | None]]:
    base = field_dir / "satellite" / "sentinel"
    if not base.exists():
        return []
    records: list[tuple[datetime, Path, Path | None, Path | None, Path | None]] = []
    for ndvi_path in sorted(base.rglob("*_ndvi.tif")):
        match = re.search(r"(\d{8})", ndvi_path.name)
        if not match:
            continue
        try:
            scene_date = datetime.strptime(match.group(1), "%Y%m%d")
        except ValueError:
            continue
        expected_scl_name = ndvi_path.name.replace("_ndvi.tif", "_scl_epsg4326.tif")
        scl_path = ndvi_path.parent / expected_scl_name
        if not scl_path.exists():
            candidates = sorted(ndvi_path.parent.glob("*_scl*.tif"))
            scl_path = candidates[0] if candidates else None
        red_path = _band_path_for(ndvi_path, "red")
        nir_path = _band_path_for(ndvi_path, "nir")
        records.append((scene_date, ndvi_path, scl_path, red_path, nir_path))
    records.sort(key=lambda item: (item[0], item[1].name))
    return records


def _read_band_on_ndvi_grid(
    band_path: Path,
    ndvi_shape: tuple[int, int],
    ndvi_transform: Any,
    ndvi_crs: Any,
) -> np.ndarray:
    """Read a raw uint16 band as float DN on the NDVI grid (0 = nodata -> NaN)."""
    with rasterio.open(band_path) as band_src:
        raw = band_src.read(1)
        band_transform = band_src.transform
        band_crs = band_src.crs or ndvi_crs
    if raw.shape == ndvi_shape and band_transform == ndvi_transform and band_crs == ndvi_crs:
        return np.where(raw == 0, np.nan, raw.astype(float))
    destination = np.zeros(ndvi_shape, dtype=raw.dtype)
    reproject(
        source=raw,
        destination=destination,
        src_transform=band_transform,
        src_crs=band_crs,
        dst_transform=ndvi_transform,
        dst_crs=ndvi_crs,
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )
    return np.where(destination == 0, np.nan, destination.astype(float))


def weather_years_for(weather: pd.DataFrame | None) -> set[int]:
    """Years that have at least one dated weather row."""
    if weather is None or len(weather) == 0 or "date" not in weather.columns:
        return set()
    parsed = pd.to_datetime(weather["date"], errors="coerce")
    return {int(year) for year in parsed.dt.year.dropna().unique()}


def kept_ndvi_years_for(scenes: pd.DataFrame | None) -> set[int]:
    """Years with at least one kept NDVI scene."""
    if (
        scenes is None
        or len(scenes) == 0
        or "kept" not in scenes.columns
        or "year" not in scenes.columns
    ):
        return set()
    kept = scenes.loc[scenes["kept"].astype(bool)]
    numeric = pd.to_numeric(kept["year"], errors="coerce").dropna()
    return {int(year) for year in numeric.unique()}


def process_ndvi_field(
    field_id: str,
    records: list[tuple[datetime, Path, Path | None, Path | None, Path | None]],
    boundary_geometry: Any,
) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    if not records:
        return pd.DataFrame(columns=SCENE_COLUMNS), warnings
    if boundary_geometry is None:
        warnings.append(f"{field_id}: boundary missing; NDVI scenes skipped")
        return pd.DataFrame(columns=SCENE_COLUMNS), warnings

    rows: list[dict[str, Any]] = []
    mask_cache: dict[tuple[Any, ...], np.ndarray] = {}
    boundary_mapping = mapping(boundary_geometry)

    for scene_date, ndvi_path, scl_path, red_path, nir_path in records:
        if scl_path is None:
            warnings.append(f"{field_id}: missing SCL beside {ndvi_path.name}")
            continue
        try:
            with rasterio.open(ndvi_path) as src:
                ndvi = src.read(1).astype(np.float64)
                if src.nodata is not None:
                    try:
                        nodata = float(src.nodata)
                        if math.isfinite(nodata):
                            ndvi = np.where(ndvi == nodata, np.nan, ndvi)
                    except (TypeError, ValueError):
                        pass
                ndvi = np.where(np.isfinite(ndvi), ndvi, np.nan)
                ndvi_shape = (src.height, src.width)
                ndvi_transform = src.transform
                ndvi_crs = src.crs or CRS.from_epsg(4326)
                crs_key = ndvi_crs.to_string()
                mask_key = (ndvi_shape, tuple(ndvi_transform), crs_key)
                if mask_key not in mask_cache:
                    geom_for_raster = boundary_mapping
                    if crs_key.upper() != "EPSG:4326":
                        geom_for_raster = transform_geom(
                            "EPSG:4326", ndvi_crs, boundary_mapping
                        )
                    mask_cache[mask_key] = geometry_mask(
                        [geom_for_raster],
                        out_shape=ndvi_shape,
                        transform=ndvi_transform,
                        invert=True,
                        all_touched=False,
                    )
                field_mask = mask_cache[mask_key]

            with rasterio.open(scl_path) as scl_src:
                scl = scl_src.read(1)
                scl_transform = scl_src.transform
                scl_crs = scl_src.crs or ndvi_crs
                scl_nodata = scl_src.nodata

            if (
                scl.shape != ndvi_shape
                or scl_transform != ndvi_transform
                or scl_crs != ndvi_crs
            ):
                destination = np.zeros(ndvi_shape, dtype=scl.dtype)
                reproject_kwargs: dict[str, Any] = {
                    "source": scl,
                    "destination": destination,
                    "src_transform": scl_transform,
                    "src_crs": scl_crs,
                    "dst_transform": ndvi_transform,
                    "dst_crs": ndvi_crs,
                    "resampling": Resampling.nearest,
                    "dst_nodata": 0,
                }
                if scl_nodata is not None:
                    reproject_kwargs["src_nodata"] = scl_nodata
                reproject(**reproject_kwargs)
                scl = destination

            # Sentinel-2 baseline 04.00 (2022-01-25 onward) adds 1000 DN to
            # every band. Recompute NDVI from the raw red/nir bands when the
            # red 1st percentile inside the field shows the offset is present.
            offset_corrected = False
            uncorrected_ndvi = None
            if scene_date.date() >= metrics.SENTINEL_OFFSET_START:
                if red_path is None:
                    warnings.append(
                        f"{field_id}: {ndvi_path.name}: scene is from on/after "
                        f"{metrics.SENTINEL_OFFSET_START.isoformat()} but has no red "
                        "band to check the baseline 04.00 offset; scene dropped"
                    )
                    continue
                red_band = _read_band_on_ndvi_grid(
                    red_path, ndvi_shape, ndvi_transform, ndvi_crs
                )
                if metrics.sentinel_offset_applies(scene_date, red_band, field_mask):
                    if nir_path is None:
                        warnings.append(
                            f"{field_id}: {ndvi_path.name}: scene needs baseline "
                            "04.00 offset correction (red 1st percentile ≥ 1000) "
                            "but the NIR band is missing; scene dropped"
                        )
                        continue
                    nir_band = _read_band_on_ndvi_grid(
                        nir_path, ndvi_shape, ndvi_transform, ndvi_crs
                    )
                    uncorrected_ndvi = ndvi
                    ndvi = metrics.offset_corrected_ndvi(red_band, nir_band)
                    offset_corrected = True

            stats = metrics.ndvi_scene_stats(
                ndvi,
                scl,
                field_mask,
                uncorrected_ndvi=uncorrected_ndvi if offset_corrected else None,
            )
        except Exception as exc:  # keep other fields running, record the skipped scene
            warnings.append(f"{field_id}: could not process {ndvi_path.name}: {exc}")
            continue

        rows.append(
            {
                "field_id": field_id,
                "date": scene_date.date().isoformat(),
                "year": int(scene_date.year),
                "kept": bool(stats["kept"]),
                "offset_corrected": bool(offset_corrected),
                "clear_pct": stats["clear_pct"],
                "mean_ndvi": stats["mean_ndvi"],
                "ndvi_uncorrected_mean": stats["uncorrected_mean_ndvi"],
                "std_ndvi": stats["std_ndvi"],
                "n_field_pixels": int(stats["n_field_pixels"]),
                "n_clear_pixels": int(stats["n_clear_pixels"]),
                "ndvi_file": ndvi_path.name,
            }
        )
    return pd.DataFrame(rows, columns=SCENE_COLUMNS), warnings


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------


