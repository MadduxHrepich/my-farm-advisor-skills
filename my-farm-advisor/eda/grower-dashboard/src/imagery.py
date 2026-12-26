"""Within-field layers for the dashboard map.

Turns the clear NDVI pixels kept by ``load.py`` into small images the page can
draw, finds ground that is weak year after year, and maps SSURGO drainage
classes inside each field. Nothing here downloads data or writes files.
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject
from scipy import ndimage
from shapely.geometry import mapping
from shapely.ops import unary_union

import metrics

ACRE_M2 = 4046.8564224
NDVI_LEVELS = 63  # stored steps between NDVI 0 and 1; 0 in the image is "no data"
PATTERN_SPAN = 0.2  # pattern image covers 0.8 to 1.2 times the field average
WEAK_RATIO = 0.95  # a pixel is weak when it is 5% or more below the field average
WEAK_YEAR_SHARE = 0.6  # ... in at least this share of the seasons (3 of 5)
MIN_YEARS = 3
MIN_PATCH_ACRES = 0.5
EDGE_PIXELS = 2  # ignore boundary pixels, which mix crop with road or ditch
MAX_PATCHES = 5
STRIP_RATIO = 6  # this many times larger than the widest circle inside it
PEAK_START, PEAK_END = "06-01", "09-15"
DRAINAGE_ORDER = [
    "Excessively drained",
    "Somewhat excessively drained",
    "Well drained",
    "Moderately well drained",
    "Somewhat poorly drained",
    "Poorly drained",
    "Very poorly drained",
]
WET_CLASSES = {"Poorly drained", "Very poorly drained"}


def _data_uri(values: np.ndarray) -> str:
    """Encode a uint8 grid as a lossless image data URI."""
    buffer = io.BytesIO()
    Image.fromarray(values.astype(np.uint8), mode="L").save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def encode_ndvi(grid: np.ndarray) -> np.ndarray:
    """Map NDVI 0-1 to 1-64; pixels with no clear reading become 0."""
    valid = np.isfinite(grid)
    scaled = np.zeros(grid.shape, dtype=np.uint8)
    scaled[valid] = 1 + np.rint(np.clip(grid[valid], 0, 1) * NDVI_LEVELS).astype(np.uint8)
    return scaled


def pixel_acres(transform: Any, latitude: float) -> float:
    """Ground area of one EPSG:4326 pixel in acres."""
    height = abs(transform.e) * 110_574.0
    width = abs(transform.a) * 111_320.0 * math.cos(math.radians(latitude))
    return width * height / ACRE_M2


def peak_grids(scenes: list[dict[str, Any]]) -> dict[int, np.ndarray]:
    """Highest-mean clear scene for each year inside the peak window."""
    best: dict[int, tuple[float, np.ndarray]] = {}
    for scene in scenes:
        year, month_day = int(scene["date"][:4]), scene["date"][5:]
        if not PEAK_START <= month_day <= PEAK_END:
            continue
        level = float(np.nanmean(scene["grid"]))
        if year not in best or level > best[year][0]:
            best[year] = (level, scene["grid"])
    return {year: grid for year, (_, grid) in sorted(best.items())}


def weak_ground(
    grids: dict[int, np.ndarray], field_mask: np.ndarray
) -> dict[str, Any] | None:
    """Find pixels that sit below the field average season after season.

    Every season is compared with its own field average, so a dry year or a
    change of crop does not count against the whole field.
    """
    if len(grids) < MIN_YEARS:
        return None
    interior = ndimage.binary_erosion(field_mask, iterations=EDGE_PIXELS)
    ratios = []
    for grid in grids.values():
        average = np.nanmean(grid[interior]) if np.isfinite(grid[interior]).any() else np.nan
        ratios.append(np.where(interior, grid / average, np.nan))
    stack = np.stack(ratios)
    seen = np.isfinite(stack).sum(axis=0)
    weak_years = (stack < WEAK_RATIO).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pattern = np.where(seen >= MIN_YEARS, np.nansum(stack, axis=0) / seen, np.nan)
    needed = np.maximum(MIN_YEARS, np.ceil(WEAK_YEAR_SHARE * seen - 1e-9))
    persistent = (seen >= MIN_YEARS) & (weak_years >= needed)
    return {
        "pattern": pattern,
        "persistent": persistent,
        "compared": seen >= MIN_YEARS,
        "years": sorted(grids),
    }


def scout_patches(
    persistent: np.ndarray, pattern: np.ndarray, transform: Any, acres_per_pixel: float
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Group weak pixels into patches big enough to walk to.

    Long, narrow shapes are counted separately. They are usually a grass
    waterway, ditch or track, not a crop problem.
    """
    labels, count = ndimage.label(persistent, structure=np.ones((3, 3)))
    kept = np.zeros(persistent.shape, dtype=bool)
    patches = []
    strips = {"count": 0, "acres": 0.0}
    for index in range(1, count + 1):
        patch = labels == index
        size = int(patch.sum())
        acres = size * acres_per_pixel
        if acres < MIN_PATCH_ACRES:
            continue
        depth = ndimage.distance_transform_edt(np.pad(patch, 1))[1:-1, 1:-1]
        widest = float(depth.max())
        if size / (math.pi * widest**2) > STRIP_RATIO:
            strips["count"] += 1
            strips["acres"] += acres
            continue
        kept |= patch
        rows, cols = np.where(depth >= widest - 0.5)
        middle_row, middle_col = ndimage.center_of_mass(patch)
        nearest = int(np.argmin((rows - middle_row) ** 2 + (cols - middle_col) ** 2))
        lon, lat = transform * (cols[nearest] + 0.5, rows[nearest] + 0.5)
        patches.append(
            {
                "lon": round(float(lon), 6),
                "lat": round(float(lat), 6),
                "acres": round(acres, 1),
                "below_pct": round(100 * (1 - float(np.nanmean(pattern[patch]))), 1),
            }
        )
    patches.sort(key=lambda item: -item["acres"])
    for number, patch in enumerate(patches[:MAX_PATCHES], start=1):
        patch["id"] = number
    strips["acres"] = round(strips["acres"], 1)
    return kept, patches[:MAX_PATCHES], strips


def _drainage_by_mukey(soil_rows: pd.DataFrame | None) -> dict[str, str]:
    """Drainage class of the largest component in each soil map unit."""
    if soil_rows is None or soil_rows.empty or "drainagecl" not in soil_rows.columns:
        return {}
    rows = soil_rows.assign(
        _mukey=soil_rows["mukey"].map(metrics.normalize_mukey),
        _pct=pd.to_numeric(soil_rows["comppct_r"], errors="coerce").fillna(0),
    ).dropna(subset=["_mukey", "drainagecl"])
    rows = rows.sort_values("_pct", ascending=False).drop_duplicates("_mukey")
    return dict(zip(rows["_mukey"], rows["drainagecl"].astype(str).str.strip()))


def drainage_zones(
    soil_path: Path, soil_rows: pd.DataFrame | None, boundary: Any
) -> list[dict[str, Any]]:
    """SSURGO drainage classes clipped to the field, one merged shape per class."""
    classes = _drainage_by_mukey(soil_rows)
    if not classes or boundary is None or not Path(soil_path).exists():
        return []
    frame = gpd.read_file(soil_path)
    if frame.empty or "mukey" not in frame.columns:
        return []
    if frame.crs is None:
        frame = frame.set_crs("EPSG:4326")
    frame = frame.to_crs("EPSG:5070")
    field = gpd.GeoSeries([boundary], crs="EPSG:4326").to_crs("EPSG:5070").iloc[0].buffer(0)
    groups: dict[str, list[Any]] = {}
    for mukey, shape in zip(frame["mukey"], frame.geometry):
        name = classes.get(metrics.normalize_mukey(mukey) or "")
        if not name or shape is None or shape.is_empty:
            continue
        part = shape.buffer(0).intersection(field)
        if part.area > 0:
            groups.setdefault(name, []).append(part)
    zones = []
    for name, parts in groups.items():
        merged = _polygons_only(unary_union(parts))
        if merged.is_empty:
            continue
        outline = gpd.GeoSeries([merged.simplify(4)], crs="EPSG:5070").to_crs("EPSG:4326")
        zones.append(
            {
                "class": name,
                "acres": round(merged.area / ACRE_M2, 1),
                "shape": outline.iloc[0],
            }
        )
    rank = {name: index for index, name in enumerate(DRAINAGE_ORDER)}
    zones.sort(key=lambda zone: rank.get(zone["class"], len(rank)))
    return zones


def _polygons_only(shape: Any) -> Any:
    """Drop stray lines and points that clipping can leave behind."""
    if shape.geom_type in ("Polygon", "MultiPolygon"):
        return shape
    parts = [part for part in getattr(shape, "geoms", []) if "Polygon" in part.geom_type]
    return unary_union(parts)


def _round_coordinates(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_round_coordinates(part) for part in value]
    return round(float(value), 5)


def wet_overlap(
    kept: np.ndarray, compared: np.ndarray, zones: list[dict[str, Any]], transform: Any
) -> dict[str, float] | None:
    """Share of weak ground on poorly drained soil, next to its share of the field."""
    wet = [zone["shape"] for zone in zones if zone["class"] in WET_CLASSES]
    if not zones or not kept.any() or not compared.any():
        return None
    if not wet:
        return {"weak_pct": 0.0, "field_pct": 0.0}
    grid = rasterize(
        [(shape, 1) for shape in wet if not shape.is_empty],
        out_shape=kept.shape,
        transform=transform,
        dtype="uint8",
    ).astype(bool)
    return {
        "weak_pct": round(100 * float((grid & kept).sum() / kept.sum()), 0),
        "field_pct": round(100 * float((grid & compared).sum() / compared.sum()), 0),
    }


def align_scenes(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Put every scene on the most common pixel grid so no image is lost.

    Neighbouring satellite tiles can be cut on slightly different grids.
    """
    keys = [(scene["grid"].shape, tuple(scene["transform"])[:6]) for scene in scenes]
    if not keys:
        return []
    common = max(sorted(set(keys)), key=keys.count)
    base = scenes[keys.index(common)]
    aligned = []
    for scene, key in zip(scenes, keys):
        if key != common:
            grid = np.full(base["grid"].shape, np.nan, dtype=np.float32)
            reproject(
                source=scene["grid"].astype(np.float32),
                destination=grid,
                src_transform=scene["transform"],
                dst_transform=base["transform"],
                src_crs="EPSG:4326",
                dst_crs="EPSG:4326",
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
            if "mask" in base:
                grid = np.where(base["mask"], grid, np.nan)
            if not np.isfinite(grid).any():
                continue
            scene = {
                **scene,
                "grid": grid,
                "transform": base["transform"],
                "mask": base.get("mask"),
                "mean": float(np.nanmean(scene["grid"])),
            }
        aligned.append(scene)
    return aligned


def _geometry(shape: Any) -> dict[str, Any]:
    data = mapping(shape)
    return {"type": data["type"], "coordinates": _round_coordinates(data["coordinates"])}


def field_layers(
    scenes: list[dict[str, Any]],
    field_mask: np.ndarray | None,
    zones: list[dict[str, Any]],
) -> dict[str, Any]:
    """Everything the page needs to draw one field."""
    payload: dict[str, Any] = {
        "drainage": [
            {
                "class": zone["class"],
                "acres": zone["acres"],
                "geometry": _geometry(_polygons_only(zone["shape"])),
            }
            for zone in zones
        ]
    }
    scenes = align_scenes(scenes)
    if scenes:
        field_mask = scenes[0].get("mask") if scenes[0].get("mask") is not None else field_mask
    if not scenes or field_mask is None or field_mask.shape != scenes[0]["grid"].shape:
        return payload

    rows, cols = np.where(field_mask)
    top, bottom = max(rows.min() - 1, 0), min(rows.max() + 2, field_mask.shape[0])
    left, right = max(cols.min() - 1, 0), min(cols.max() + 2, field_mask.shape[1])
    window = (slice(top, bottom), slice(left, right))
    transform = scenes[0]["transform"]
    west, north = transform * (left, top)
    east, south = transform * (right, bottom)
    acres_per_pixel = pixel_acres(transform, (north + south) / 2)

    payload["bounds"] = [round(value, 7) for value in (west, south, east, north)]
    payload["size"] = [int(right - left), int(bottom - top)]
    payload["scenes"] = [
        {
            "date": scene["date"],
            "mean": round(float(scene.get("mean", np.nanmean(scene["grid"]))), 3),
            "clear": round(scene["clear_pct"]),
            "img": _data_uri(encode_ndvi(scene["grid"][window])),
        }
        for scene in scenes
    ]

    weak = weak_ground(peak_grids(scenes), field_mask)
    if weak is None:
        return payload
    kept, patches, strips = scout_patches(
        weak["persistent"], weak["pattern"], transform, acres_per_pixel
    )
    scaled = np.zeros(field_mask.shape, dtype=np.uint8)
    valid = np.isfinite(weak["pattern"])
    position = (weak["pattern"][valid] - (1 - PATTERN_SPAN)) / (2 * PATTERN_SPAN)
    scaled[valid] = 1 + np.rint(np.clip(position, 0, 1) * NDVI_LEVELS).astype(np.uint8)
    payload["pattern"] = _data_uri(scaled[window])
    payload["weak"] = {
        "img": _data_uri(np.where(kept, 1, 0)[window]),
        "acres": round(float(kept.sum()) * acres_per_pixel, 1),
        "share_pct": round(100 * float(kept.sum() / max(weak["compared"].sum(), 1)), 1),
        "years": weak["years"],
        "patches": patches,
        "strips": strips,
        "wet": wet_overlap(kept, weak["compared"], zones, transform),
    }
    return payload


def build_imagery(loaded: Any) -> dict[str, dict[str, Any]]:
    return {
        item.field_id: field_layers(item.scene_grids, None, item.drainage)
        for item in loaded.fields
    }
