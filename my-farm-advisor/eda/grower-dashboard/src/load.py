"""Input discovery and loading for the grower dashboard.

All runtime inputs are read from ``${DATA_PIPELINE_DATA_ROOT}/data-pipeline``.
This module never writes files and never downloads anything.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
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

import imagery
import metrics

ACRE_M2 = 4046.8564224
WEATHER_COLUMNS = [
    "field_id",
    "lat",
    "lon",
    "date",
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "RH2M",
    "WS10M",
]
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


def natural_key(text: object) -> list[object]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(text))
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
    return pipeline_dir / "growers" / grower_slug / "derived" / "dashboard"


@dataclass
class FieldRecord:
    field_id: str
    display_name: str
    farm_slug: str
    field_dir: Path
    geometry: Any
    geometry_geojson: dict[str, Any] | None
    centroid_lon: float | None
    centroid_lat: float | None
    county: str
    state: str
    area_acres: float | None
    weather: pd.DataFrame
    weather_present: bool
    weather_days: int | None
    scenes: pd.DataFrame
    has_ndvi_input: bool
    ndvi_file_count: int
    crop_by_year: dict[int, dict[str, Any]]
    soil: dict[str, Any]
    scene_grids: list[dict[str, Any]] = field(default_factory=list)
    drainage: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class LoadedGrower:
    grower_slug: str
    grower_name: str
    pipeline_dir: Path
    grower_dir: Path
    years: list[int]
    latest_year: int | None
    fields: list[FieldRecord]
    field_summary: pd.DataFrame
    field_year: pd.DataFrame
    scenes: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    def field_by_id(self, field_id: str) -> FieldRecord | None:
        lookup = str(field_id).strip().lower()
        for item in self.fields:
            if item.field_id.lower() == lookup:
                return item
        return None


# ---------------------------------------------------------------------------
# Grower / farm / field metadata
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _grower_name(grower_dir: Path, slug: str) -> str:
    meta = _read_json(grower_dir / "grower.json")
    for key in ("display_name", "name", "grower_name"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip() not in ("", slug):
            return value.strip()
    return slug.replace("-", " ").replace("_", " ").title()


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _load_boundary(path: Path) -> dict[str, Any] | None:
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


def _load_cdl_rows(tables_dir: Path, farm_slug: str) -> pd.DataFrame:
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


def _dominant_crops(cdl_rows: pd.DataFrame) -> dict[int, dict[str, Any]]:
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


def _load_soil_rows(tables_dir: Path, farm_slug: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if tables_dir.exists():
        for path in sorted(tables_dir.glob("*_fields_soil.csv")):
            try:
                frame = pd.read_csv(path, encoding="utf-8-sig")
            except pd.errors.EmptyDataError:
                continue
            if frame.empty:
                continue
            if "field_id" not in frame.columns:
                raise ValueError(f"Soil table missing field_id: {path}")
            frame["_farm_slug"] = farm_slug
            frame["_field_key"] = frame["field_id"].astype(str).str.strip().str.lower()
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def _load_soil_map_unit_areas(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    frame = gpd.read_file(path)
    if frame.empty or "mukey" not in frame.columns or "geometry" not in frame.columns:
        return {}
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:5070")
    areas: dict[str, float] = {}
    for mukey_value, geometry in zip(frame["mukey"], frame.geometry):
        mukey = metrics.normalize_mukey(mukey_value)
        if mukey is None or geometry is None or geometry.is_empty:
            continue
        try:
            area = float(geometry.area)
        except Exception:
            continue
        if math.isfinite(area) and area > 0:
            areas[mukey] = areas.get(mukey, 0.0) + area
    return areas


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------


def _load_weather(path: Path) -> tuple[pd.DataFrame, bool, int | None]:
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


def _discover_ndvi_files(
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


def storyline_years_for(field: FieldRecord, analysis_years: list[int]) -> list[int]:
    """Years eligible for storyline PNGs/dropdown: weather AND >=1 kept NDVI scene."""
    weather_years = weather_years_for(field.weather)
    ndvi_years = kept_ndvi_years_for(field.scenes)
    allowed = set(int(year) for year in analysis_years)
    return sorted(
        int(year)
        for year in allowed
        if int(year) in weather_years and int(year) in ndvi_years
    )


def _process_ndvi_field(
    field_id: str,
    records: list[tuple[datetime, Path, Path | None, Path | None, Path | None]],
    boundary_geometry: Any,
    collector: list[dict[str, Any]] | None = None,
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

        if collector is not None and stats["kept"]:
            clear = (
                field_mask
                & ~np.isin(scl, list(metrics.SCL_DROP_CLASSES))
                & np.isfinite(ndvi)
            )
            collector.append(
                {
                    "date": scene_date.date().isoformat(),
                    "grid": np.where(clear, ndvi, np.nan).astype(np.float32),
                    "mask": field_mask,
                    "transform": ndvi_transform,
                    "clear_pct": float(stats["clear_pct"]),
                }
            )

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


def _mean_or_none(series: pd.Series) -> float | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return None
    value = float(numeric.mean())
    return value if math.isfinite(value) else None


def _count_or_none(series: pd.Series) -> int | None:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return None
    return int(numeric.sum())


def load_grower(grower_slug: str, pipeline_dir: Path | None = None) -> LoadedGrower:
    pipeline = Path(pipeline_dir) if pipeline_dir is not None else resolve_pipeline_dir()
    grower_dir = pipeline / "growers" / grower_slug
    if not grower_dir.is_dir():
        raise FileNotFoundError(f"Grower directory does not exist: {grower_dir}")
    farms_root = grower_dir / "farms"
    if not farms_root.is_dir():
        raise FileNotFoundError(f"Grower has no farms directory: {farms_root}")

    warnings: list[str] = []
    fields: list[FieldRecord] = []

    farm_dirs = sorted(
        [path for path in farms_root.iterdir() if path.is_dir()],
        key=lambda path: natural_key(path.name),
    )
    for farm_dir in farm_dirs:
        fields_dir = farm_dir / "fields"
        if not fields_dir.is_dir():
            continue
        tables_dir = farm_dir / "derived" / "tables"
        cdl_all = _load_cdl_rows(tables_dir, farm_dir.name)
        soil_all = _load_soil_rows(tables_dir, farm_dir.name)

        field_dirs = sorted(
            [path for path in fields_dir.iterdir() if path.is_dir()],
            key=lambda path: natural_key(path.name),
        )
        for field_dir in field_dirs:
            field_id = field_dir.name
            field_meta = _read_json(field_dir / "field.json")
            display_name = (
                str(field_meta.get("display_name") or "").strip() or field_id
            )
            boundary = _load_boundary(field_dir / "boundary" / "field_boundary.geojson")
            if boundary is None:
                warnings.append(f"{field_id}: boundary missing or empty")
                boundary = {
                    "geometry": None,
                    "geometry_geojson": None,
                    "centroid_lon": None,
                    "centroid_lat": None,
                    "county": "",
                    "state": "",
                    "area_acres": None,
                }

            weather, weather_present, weather_days = _load_weather(
                field_dir / "weather" / "daily_weather.csv"
            )

            ndvi_files = _discover_ndvi_files(field_dir)
            scene_grids: list[dict[str, Any]] = []
            scenes, scene_warnings = _process_ndvi_field(
                field_id, ndvi_files, boundary["geometry"], collector=scene_grids
            )
            warnings.extend(scene_warnings)
            has_ndvi_input = len(ndvi_files) > 0

            # CDL crop lookup for this field.
            if cdl_all.empty:
                field_cdl = cdl_all
            else:
                field_cdl = cdl_all.loc[cdl_all["_field_key"] == field_id.lower()]
            crop_by_year = _dominant_crops(field_cdl)

            # Soil index for this field.
            soil_areas = _load_soil_map_unit_areas(
                field_dir / "soil" / "ssurgo_soil_types.geojson"
            )
            if soil_all.empty:
                field_soil_rows = soil_all
            else:
                field_soil_rows = soil_all.loc[
                    (soil_all["_farm_slug"] == farm_dir.name)
                    & (soil_all["_field_key"] == field_id.lower())
                ]
            soil = metrics.compute_soil_score(field_soil_rows, soil_areas)

            fields.append(
                FieldRecord(
                    field_id=field_id,
                    display_name=display_name,
                    farm_slug=farm_dir.name,
                    field_dir=field_dir,
                    geometry=boundary["geometry"],
                    geometry_geojson=boundary["geometry_geojson"],
                    centroid_lon=boundary["centroid_lon"],
                    centroid_lat=boundary["centroid_lat"],
                    county=boundary["county"],
                    state=boundary["state"],
                    area_acres=boundary["area_acres"],
                    weather=weather,
                    weather_present=weather_present,
                    weather_days=weather_days,
                    scenes=scenes,
                    has_ndvi_input=has_ndvi_input,
                    ndvi_file_count=len(ndvi_files),
                    crop_by_year=crop_by_year,
                    soil=soil,
                    scene_grids=scene_grids,
                    drainage=imagery.drainage_zones(
                        field_dir / "soil" / "ssurgo_soil_types.geojson",
                        field_soil_rows,
                        boundary["geometry"],
                    ),
                )
            )

    if not fields:
        raise FileNotFoundError(f"No field folders found for grower {grower_slug}")

    # Charts, dropdowns, and storyline PNGs use only years that have weather
    # data. CDL-only or NDVI-only years stay out of the year list and subtitle.
    year_set: set[int] = set()
    for item in fields:
        year_set.update(weather_years_for(item.weather))
    years = sorted(year_set)
    latest_year = max(years) if years else None

    field_year_rows: list[dict[str, Any]] = []
    field_summary_rows: list[dict[str, Any]] = []
    all_scene_frames: list[pd.DataFrame] = []

    for item in fields:
        if len(item.scenes) > 0:
            all_scene_frames.append(item.scenes.copy())
        else:
            all_scene_frames.append(pd.DataFrame(columns=SCENE_COLUMNS))

        field_year_subset: list[dict[str, Any]] = []
        for year in years:
            weather_metrics = metrics.weather_season_metrics(item.weather, year)
            peak = metrics.peak_ndvi_from_scenes(item.scenes, year)
            crop_info = item.crop_by_year.get(year)
            kept_year: int | None = None
            if item.has_ndvi_input and len(item.scenes) > 0:
                subset = item.scenes.loc[
                    (item.scenes["year"] == int(year)) & item.scenes["kept"].astype(bool)
                ]
                kept_year = int(len(subset))
            row = {
                "field_id": item.field_id,
                "display_name": item.display_name,
                "farm": item.farm_slug,
                "year": int(year),
                "crop_name": crop_info.get("crop_name") if crop_info else None,
                "crop_code": crop_info.get("crop_code") if crop_info else None,
                "crop_pct": crop_info.get("crop_pct") if crop_info else None,
                "season_rain_mm": weather_metrics["season_rain_mm"],
                "gdd_c": weather_metrics["gdd_c"],
                "heat_days_32c": weather_metrics["heat_days_32c"],
                "heavy_rain_days_25mm": weather_metrics["heavy_rain_days_25mm"],
                "longest_dry_spell_days": weather_metrics["longest_dry_spell_days"],
                "season_observed_days": weather_metrics["season_observed_days"],
                "peak_ndvi": peak["peak_ndvi"],
                "peak_date": peak["peak_date"],
                "peak_ndvi_sd": peak["peak_ndvi_sd"],
                "peak_clear_pct": peak["peak_clear_pct"],
                "peak_scene_count": int(peak["peak_scene_count"]),
                "kept_ndvi_scenes_year": kept_year,
            }
            field_year_subset.append(row)
            field_year_rows.append(row)

        subset_frame = pd.DataFrame(field_year_subset)
        if latest_year is not None and not subset_frame.empty:
            latest_row = subset_frame.loc[
                subset_frame["year"] == int(latest_year)
            ].iloc[0]
            latest_peak = latest_row["peak_ndvi"]
            latest_peak_date = latest_row["peak_date"]
            latest_peak_sd = latest_row["peak_ndvi_sd"]
            latest_peak_clear = latest_row["peak_clear_pct"]
        else:
            latest_peak = None
            latest_peak_date = None
            latest_peak_sd = None
            latest_peak_clear = None

        latest_crop = None
        latest_crop_year = None
        allowed_crop_years = [
            int(year) for year in item.crop_by_year if int(year) in year_set
        ]
        if allowed_crop_years:
            latest_crop_year = max(allowed_crop_years)
            latest_crop = item.crop_by_year[latest_crop_year]["crop_name"]

        kept_total = (
            int(item.scenes["kept"].astype(bool).sum())
            if len(item.scenes) > 0
            else None
        )

        summary = {
            "field_id": item.field_id,
            "display_name": item.display_name,
            "farm": item.farm_slug,
            "county": item.county,
            "state": item.state,
            "area_acres": item.area_acres,
            "centroid_lon": item.centroid_lon,
            "centroid_lat": item.centroid_lat,
            "has_soil_data": bool(item.soil.get("has_soil_data")),
            "soil_score": item.soil.get("soil_score"),
            "soil_om_part": item.soil.get("soil_om_part"),
            "soil_ph_part": item.soil.get("soil_ph_part"),
            "soil_awc_part": item.soil.get("soil_awc_part"),
            "soil_drainage_part": item.soil.get("soil_drainage_part"),
            "soil_om_pct": item.soil.get("soil_om_pct"),
            "soil_ph": item.soil.get("soil_ph"),
            "soil_awc": item.soil.get("soil_awc"),
            "soil_drainage_factor": item.soil.get("soil_drainage_factor"),
            "soil_map_units": item.soil.get("soil_map_units"),
            "soil_components": item.soil.get("soil_components"),
            "has_ndvi_input": bool(item.has_ndvi_input),
            "ndvi_file_count": int(item.ndvi_file_count),
            "kept_ndvi_scenes": kept_total,
            "mean_peak_ndvi": _mean_or_none(subset_frame.get("peak_ndvi", pd.Series(dtype=float))),
            "mean_peak_ndvi_sd": _mean_or_none(subset_frame.get("peak_ndvi_sd", pd.Series(dtype=float))),
            "latest_peak_ndvi": latest_peak,
            "latest_peak_date": latest_peak_date,
            "latest_peak_ndvi_sd": latest_peak_sd,
            "latest_peak_clear_pct": latest_peak_clear,
            "latest_crop": latest_crop,
            "latest_crop_year": latest_crop_year,
            "mean_season_rain": _mean_or_none(
                subset_frame.get("season_rain_mm", pd.Series(dtype=float))
            ),
            "weather_years": int(
                pd.to_numeric(
                    subset_frame.get("season_rain_mm", pd.Series(dtype=float)),
                    errors="coerce",
                )
                .dropna()
                .shape[0]
            ),
            "mean_gdd": _mean_or_none(subset_frame.get("gdd_c", pd.Series(dtype=float))),
            "mean_heat_days_32c": _mean_or_none(
                subset_frame.get("heat_days_32c", pd.Series(dtype=float))
            ),
            "mean_heavy_rain_days_25mm": _mean_or_none(
                subset_frame.get("heavy_rain_days_25mm", pd.Series(dtype=float))
            ),
            "mean_longest_dry_spell_days": _mean_or_none(
                subset_frame.get("longest_dry_spell_days", pd.Series(dtype=float))
            ),
            "weather_present": bool(item.weather_present),
            "weather_days": item.weather_days,
        }
        field_summary_rows.append(summary)

    field_year_columns = [
        "field_id",
        "display_name",
        "farm",
        "year",
        "crop_name",
        "crop_code",
        "crop_pct",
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
    field_year_frame = pd.DataFrame(field_year_rows, columns=field_year_columns)
    if not field_year_frame.empty:
        field_year_frame["year"] = field_year_frame["year"].astype(int)
        field_year_frame["_order"] = field_year_frame["field_id"].map(
            {field.field_id: index for index, field in enumerate(fields)}
        )
        field_year_frame = (
            field_year_frame.sort_values(["_order", "year"])
            .drop(columns="_order")
            .reset_index(drop=True)
        )

    summary_columns = [
        "field_id",
        "display_name",
        "farm",
        "county",
        "state",
        "area_acres",
        "centroid_lon",
        "centroid_lat",
        "has_soil_data",
        "soil_score",
        "soil_om_part",
        "soil_ph_part",
        "soil_awc_part",
        "soil_drainage_part",
        "soil_om_pct",
        "soil_ph",
        "soil_awc",
        "soil_drainage_factor",
        "soil_map_units",
        "soil_components",
        "has_ndvi_input",
        "ndvi_file_count",
        "kept_ndvi_scenes",
        "mean_peak_ndvi",
        "mean_peak_ndvi_sd",
        "latest_peak_ndvi",
        "latest_peak_date",
        "latest_peak_ndvi_sd",
        "latest_peak_clear_pct",
        "latest_crop",
        "latest_crop_year",
        "mean_season_rain",
        "weather_years",
        "mean_gdd",
        "mean_heat_days_32c",
        "mean_heavy_rain_days_25mm",
        "mean_longest_dry_spell_days",
        "weather_present",
        "weather_days",
    ]
    field_summary_frame = pd.DataFrame(field_summary_rows, columns=summary_columns)

    if all_scene_frames:
        scenes_frame = pd.concat(all_scene_frames, ignore_index=True)
        if not scenes_frame.empty:
            scenes_frame["field_id"] = scenes_frame["field_id"].astype(str)
            scenes_frame["kept"] = scenes_frame["kept"].astype(bool)
            scenes_frame["_order"] = scenes_frame["field_id"].map(
                {field.field_id: index for index, field in enumerate(fields)}
            )
            scenes_frame = (
                scenes_frame.sort_values(["_order", "date"])
                .drop(columns="_order")
                .reset_index(drop=True)
            )
        else:
            scenes_frame = pd.DataFrame(columns=SCENE_COLUMNS)
    else:
        scenes_frame = pd.DataFrame(columns=SCENE_COLUMNS)

    return LoadedGrower(
        grower_slug=grower_slug,
        grower_name=_grower_name(grower_dir, grower_slug),
        pipeline_dir=pipeline,
        grower_dir=grower_dir,
        years=years,
        latest_year=latest_year,
        fields=fields,
        field_summary=field_summary_frame,
        field_year=field_year_frame,
        scenes=scenes_frame,
        warnings=warnings,
    )
