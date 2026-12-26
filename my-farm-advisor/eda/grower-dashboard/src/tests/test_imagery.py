"""Tests for the within-field layers, on small synthetic grids."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from affine import Affine
from shapely.geometry import GeometryCollection, LineString, box

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imagery  # noqa: E402

TRANSFORM = Affine(0.000125, 0, -94.0, 0, -0.00009, 43.0)


def scene(date: str, base: float, weak: float | None = None) -> dict:
    grid = np.full((60, 60), base)
    if weak is not None:
        grid[20:30, 20:30] = weak
    return {"date": date, "grid": grid, "transform": TRANSFORM, "clear_pct": 100.0}


class ImageryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mask = np.ones((60, 60), dtype=bool)

    def test_encoding_keeps_no_data_apart_from_zero(self) -> None:
        coded = imagery.encode_ndvi(np.array([[np.nan, 0.0, 1.0, 1.4]]))
        self.assertEqual(coded.tolist(), [[0, 1, 64, 64]])

    def test_peak_uses_highest_scene_inside_window(self) -> None:
        grids = imagery.peak_grids(
            [scene("2023-05-01", 0.99), scene("2023-07-01", 0.7), scene("2023-08-01", 0.9)]
        )
        self.assertAlmostEqual(float(grids[2023].mean()), 0.9)

    def test_weak_in_three_of_five_years_is_found(self) -> None:
        scenes = [
            scene(f"{year}-08-01", 0.9, 0.6 if year < 2024 else None)
            for year in range(2021, 2026)
        ]
        layers = imagery.field_layers(scenes, self.mask, [])
        weak = layers["weak"]
        expected = 100 * imagery.pixel_acres(TRANSFORM, 43.0)
        self.assertAlmostEqual(weak["acres"], expected, delta=0.1)
        self.assertEqual(len(weak["patches"]), 1)
        spot = weak["patches"][0]
        self.assertTrue(-94 + 20 * 0.000125 < spot["lon"] < -94 + 30 * 0.000125)
        self.assertTrue(43 - 30 * 0.00009 < spot["lat"] < 43 - 20 * 0.00009)

    def test_weak_in_two_of_five_years_is_not_persistent(self) -> None:
        scenes = [
            scene(f"{year}-08-01", 0.9, 0.6 if year < 2023 else None)
            for year in range(2021, 2026)
        ]
        self.assertEqual(imagery.field_layers(scenes, self.mask, [])["weak"]["acres"], 0)

    def test_a_poor_year_across_the_field_is_not_weak_ground(self) -> None:
        scenes = [scene(f"{year}-08-01", 0.5 + year % 3 / 10) for year in range(2021, 2026)]
        self.assertEqual(imagery.field_layers(scenes, self.mask, [])["weak"]["patches"], [])

    def test_long_narrow_strip_is_not_counted_as_weak_ground(self) -> None:
        weak = np.zeros((60, 60), dtype=bool)
        weak[30:33, 5:55] = True
        weak[5:15, 5:15] = True
        kept, patches, strips = imagery.scout_patches(
            weak, np.where(weak, 0.8, 1.0), TRANSFORM, 0.025
        )
        self.assertEqual((len(patches), strips["count"]), (1, 1))
        self.assertEqual(int(kept.sum()), 100)

    def test_pin_sits_near_the_middle_of_a_patch(self) -> None:
        weak = np.zeros((60, 60), dtype=bool)
        weak[10:20, 10:40] = True
        _, patches, _ = imagery.scout_patches(
            weak, np.where(weak, 0.8, 1.0), TRANSFORM, 0.025
        )
        self.assertAlmostEqual(patches[0]["lon"], -94 + 25 * 0.000125, delta=0.0002)

    def test_too_few_years_gives_no_weak_layer(self) -> None:
        layers = imagery.field_layers([scene("2024-08-01", 0.9, 0.5)], self.mask, [])
        self.assertNotIn("weak", layers)
        self.assertEqual(len(layers["scenes"]), 1)

    def test_images_on_a_shifted_grid_are_kept(self) -> None:
        scenes = [scene(f"{year}-08-01", 0.9, 0.6) for year in range(2021, 2026)]
        for item in scenes[3:]:
            item["grid"] = np.pad(item["grid"], ((4, 0), (6, 0)), constant_values=np.nan)
            item["transform"] = TRANSFORM * Affine.translation(-6, -4)
        layers = imagery.field_layers(scenes, self.mask, [])
        self.assertEqual(len(layers["scenes"]), 5)
        self.assertEqual(layers["weak"]["years"], [2021, 2022, 2023, 2024, 2025])
        self.assertEqual(len(layers["weak"]["patches"]), 1)

    def test_no_imagery_still_returns_drainage(self) -> None:
        zones = [{"class": "Poorly drained", "acres": 5.0, "shape": box(-94, 42.9, -93.9, 43)}]
        layers = imagery.field_layers([], None, zones)
        self.assertEqual(layers["drainage"][0]["class"], "Poorly drained")
        self.assertNotIn("scenes", layers)

    def test_stray_lines_are_removed_from_clipped_soil(self) -> None:
        mixed = GeometryCollection([box(0, 0, 1, 1), LineString([(2, 2), (3, 3)])])
        self.assertEqual(imagery._polygons_only(mixed).geom_type, "Polygon")

    def test_wet_overlap_compares_weak_ground_with_the_field(self) -> None:
        kept = np.zeros((60, 60), dtype=bool)
        kept[:10, :10] = True
        west_half = box(-94.0, 43 - 60 * 0.00009, -94 + 30 * 0.000125, 43.0)
        zones = [{"class": "Poorly drained", "acres": 1.0, "shape": west_half}]
        result = imagery.wet_overlap(kept, self.mask, zones, TRANSFORM)
        self.assertEqual(result, {"weak_pct": 100.0, "field_pct": 50.0})


if __name__ == "__main__":
    unittest.main()
