"""Unit tests for the field-season storyline skill.

Run from this skill's src folder: python -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_storyline  # noqa: E402
import metrics  # noqa: E402
import storyline  # noqa: E402


class GddTests(unittest.TestCase):
    def test_tmax_cap_tmin_floor_and_base(self):
        tmax = pd.Series([20.0, 40.0, 5.0, 15.0])
        tmin = pd.Series([10.0, 30.0, 0.0, 5.0])
        result = metrics.daily_gdd(tmax, tmin).tolist()
        # Adjust: (20,10)->5; (30,30)->20; (5,10)->0; (15,10)->2.5
        self.assertEqual(result, [5.0, 20.0, 0.0, 2.5])

    def test_nan_propagates(self):
        result = metrics.daily_gdd(pd.Series([np.nan]), pd.Series([10.0]))
        self.assertTrue(pd.isna(result.iloc[0]))


class WeatherSeasonTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2023-04-15", "2023-10-15", freq="D")
        self.weather = pd.DataFrame(
            {
                "date": self.dates,
                "T2M_MAX": 32.0,
                "T2M_MIN": 10.0,
                "PRECTOTCORR": 0.0,
            }
        )


    def test_daily_gdd_series_cumulative(self):
        weather = self.weather.copy()
        series = metrics.daily_season_series(weather, 2023)
        self.assertEqual(len(series), 184)  # Apr 15 - Oct 15 inclusive
        self.assertAlmostEqual(series["gdd_c"].sum(), 184 * 10.0)
        self.assertTrue(series["cumulative_gdd_c"].notna().all())


class NdviTests(unittest.TestCase):
    def test_clear_threshold_and_scl_mask(self):
        ndvi = np.array(
            [
                [0.2, 0.4, 0.6, 0.8],
                [0.3, 0.5, 0.7, 0.9],
                [0.1, 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
            ],
            dtype=float,
        )
        scl = np.full((4, 4), 4, dtype=np.int16)
        scl[0, 0:2] = 9  # cloud high -> drop
        scl[1, 0:2] = 3  # cloud shadow -> drop
        mask = np.ones((4, 4), dtype=bool)
        mask[3, :] = False  # outside boundary: must be ignored
        stats = metrics.ndvi_scene_stats(ndvi, scl, mask)
        self.assertEqual(stats["n_field_pixels"], 12)
        self.assertEqual(stats["n_clear_pixels"], 8)
        self.assertAlmostEqual(stats["clear_pct"], 100.0 * 8 / 12)
        clear_values = np.array([0.6, 0.8, 0.7, 0.9, 0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(stats["mean_ndvi"], float(clear_values.mean()))
        self.assertAlmostEqual(stats["std_ndvi"], float(clear_values.std()))
        self.assertTrue(stats["kept"])

    def test_below_sixty_percent_not_kept(self):
        ndvi = np.ones((2, 5), dtype=float)
        scl = np.full((2, 5), 4, dtype=np.int16)
        scl[0, :] = 8
        scl[1, 0] = 8  # 6 of 10 dropped, 4 of 10 clear = 40%, below the 60% threshold
        mask = np.ones((2, 5), dtype=bool)
        stats = metrics.ndvi_scene_stats(ndvi, scl, mask)
        self.assertAlmostEqual(stats["clear_pct"], 40.0)
        self.assertFalse(stats["kept"])

    def test_nan_ndvi_not_clear(self):
        ndvi = np.array([[0.5, np.nan], [0.5, 0.5]])
        scl = np.full((2, 2), 4, dtype=np.int16)
        mask = np.ones((2, 2), dtype=bool)
        stats = metrics.ndvi_scene_stats(ndvi, scl, mask)
        self.assertEqual(stats["n_clear_pixels"], 3)
        self.assertAlmostEqual(stats["clear_pct"], 75.0)
        self.assertTrue(stats["kept"])


class NdviOffsetTests(unittest.TestCase):
    def test_offset_corrected_ndvi_expected_value(self):
        # Baseline 04.00 raw bands: red 1294, nir 5711 -> subtract 1000 each.
        red = np.array([[1294.0, 900.0]])
        nir = np.array([[5711.0, 2000.0]])
        result = metrics.offset_corrected_ndvi(red, nir)
        expected = (4711.0 - 294.0) / (4711.0 + 294.0)
        self.assertAlmostEqual(float(result[0, 0]), expected, places=6)
        self.assertAlmostEqual(float(result[0, 0]), 0.8825, places=3)
        # band - 1000 floored at 1: red 900 -> 1, nir 2000 -> 1000.
        self.assertAlmostEqual(
            float(result[0, 1]), (1000.0 - 1.0) / (1000.0 + 1.0), places=6
        )

    def test_offset_corrected_ndvi_treats_zero_band_as_nodata(self):
        result = metrics.offset_corrected_ndvi(
            np.array([[0.0, 1294.0]]), np.array([[5711.0, 0.0]])
        )
        self.assertTrue(np.isnan(result[0, 0]))
        self.assertTrue(np.isnan(result[0, 1]))

    def test_sentinel_offset_applies_date_and_red_percentile(self):
        red = np.full((4, 4), 1200.0)
        mask = np.ones((4, 4), dtype=bool)
        # 2021 scene stays unchanged even if bands look offset.
        self.assertFalse(
            metrics.sentinel_offset_applies("2021-07-01", red, mask)
        )
        # Post-baseline date with red 1st percentile >= 1000 needs correction.
        self.assertTrue(
            metrics.sentinel_offset_applies("2022-01-25", red, mask)
        )
        self.assertTrue(
            metrics.sentinel_offset_applies("2023-08-10", red, mask)
        )
        # Low red (no 1000 DN offset) is left as is.
        low_red = np.full((4, 4), 600.0)
        self.assertFalse(
            metrics.sentinel_offset_applies("2023-08-10", low_red, mask)
        )
        # Nodata zeros do not drag the percentile down.
        with_zeros = red.copy()
        with_zeros[0, :] = 0.0
        self.assertTrue(
            metrics.sentinel_offset_applies("2023-08-10", with_zeros, mask)
        )

    def test_uncorrected_mean_recorded_beside_corrected_mean(self):
        scl = np.full((2, 2), 4, dtype=np.int16)
        mask = np.ones((2, 2), dtype=bool)
        raw_ndvi = np.full((2, 2), 0.25)
        corrected = metrics.offset_corrected_ndvi(
            np.full((2, 2), 1294.0), np.full((2, 2), 5711.0)
        )
        stats = metrics.ndvi_scene_stats(
            corrected, scl, mask, uncorrected_ndvi=raw_ndvi
        )
        self.assertAlmostEqual(stats["mean_ndvi"], 0.8825, places=3)
        self.assertAlmostEqual(stats["uncorrected_mean_ndvi"], 0.25)
        # Without a separate uncorrected array, uncorrected equals mean_ndvi.
        plain = metrics.ndvi_scene_stats(raw_ndvi, scl, mask)
        self.assertAlmostEqual(plain["uncorrected_mean_ndvi"], 0.25)


class StorylineEventTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2023-04-15", "2023-10-15", freq="D")
        weather = pd.DataFrame(
            {
                "date": dates,
                "PRECTOTCORR": 1.5,
                "T2M_MAX": 25.0,
                "T2M_MIN": 15.0,
            }
        )
        weather.loc[weather["date"] == "2023-06-10", "PRECTOTCORR"] = 30.0
        weather.loc[weather["date"] == "2023-07-20", "PRECTOTCORR"] = 40.0
        weather.loc[weather["date"] == "2023-08-01", "PRECTOTCORR"] = 26.0
        weather.loc[
            (weather["date"] >= "2023-07-01") & (weather["date"] <= "2023-07-15"),
            "PRECTOTCORR",
        ] = 0.0
        weather.loc[
            (weather["date"] >= "2023-07-01") & (weather["date"] <= "2023-07-03"),
            "T2M_MAX",
        ] = 33.0
        weather.loc[
            (weather["date"] >= "2023-08-01") & (weather["date"] <= "2023-08-05"),
            "T2M_MAX",
        ] = 34.0
        self.weather = weather
        self.ndvi = pd.DataFrame(
            [
                {"date": "2023-04-20", "kept": True, "mean_ndvi": 0.90, "std_ndvi": 0.05, "clear_pct": 80.0},
                {"date": "2023-06-10", "kept": True, "mean_ndvi": 0.40, "std_ndvi": 0.06, "clear_pct": 82.0},
                {"date": "2023-07-10", "kept": True, "mean_ndvi": 0.60, "std_ndvi": 0.07, "clear_pct": 84.0},
                {"date": "2023-07-20", "kept": False, "mean_ndvi": 0.95, "std_ndvi": 0.08, "clear_pct": 30.0},
                {"date": "2023-08-10", "kept": True, "mean_ndvi": 0.70, "std_ndvi": 0.09, "clear_pct": 86.0},
                {"date": "2023-09-10", "kept": True, "mean_ndvi": 0.45, "std_ndvi": 0.10, "clear_pct": 88.0},
                {"date": "2023-10-01", "kept": True, "mean_ndvi": 0.50, "std_ndvi": 0.11, "clear_pct": 90.0},
            ]
        )

    def test_event_extraction(self):
        events = storyline.extract_season_events(self.weather, self.ndvi, 2023)
        by_type = {}
        for event in events:
            by_type.setdefault(event["type"], []).append(event)

        heavy = sorted(by_type["heavy_rain"], key=lambda e: e["value_mm"], reverse=True)
        self.assertEqual([e["value_mm"] for e in heavy], [40.0, 30.0])
        self.assertEqual([e["date"] for e in heavy], ["2023-07-20", "2023-06-10"])

        heat = by_type["heat_run"][0]
        self.assertEqual(heat["days"], 5)
        self.assertEqual(heat["start_date"], "2023-08-01")
        self.assertEqual(heat["end_date"], "2023-08-05")
        self.assertEqual(heat["max_tmax_c"], 34.0)

        dry = by_type["dry_spell"][0]
        self.assertEqual(dry["days"], 15)
        self.assertEqual(dry["start_date"], "2023-07-01")
        self.assertEqual(dry["end_date"], "2023-07-15")

        peak = by_type["peak_ndvi"][0]
        self.assertEqual(peak["date"], "2023-08-10")
        self.assertAlmostEqual(peak["value"], 0.70)

        change = by_type["ndvi_change"][0]
        self.assertEqual(change["start_date"], "2023-04-20")
        self.assertEqual(change["end_date"], "2023-06-10")
        self.assertAlmostEqual(change["delta"], -0.50)
        self.assertEqual(change["direction"], "drop")

    def test_captions_length_and_values(self):
        events = storyline.extract_season_events(self.weather, self.ndvi, 2023)
        captions = storyline.storyline_captions(self.weather, self.ndvi, events, 2023)
        self.assertGreaterEqual(len(captions), 3)
        self.assertLessEqual(len(captions), 5)
        joined = " ".join(captions)
        self.assertIn("Peak NDVI 0.70", joined)
        self.assertIn("345.0 mm", joined)
        self.assertIn("15 days", joined)
        self.assertIn("5 days", joined)

        empty_events = storyline.extract_season_events(pd.DataFrame(), pd.DataFrame(), 2023)
        self.assertEqual(empty_events, [])
        empty_captions = storyline.storyline_captions(pd.DataFrame(), pd.DataFrame(), [], 2023)
        self.assertGreaterEqual(len(empty_captions), 3)
        self.assertLessEqual(len(empty_captions), 5)

    def test_no_heavy_events_below_thresholds(self):
        weather = pd.DataFrame(
            {
                "date": pd.date_range("2023-04-15", "2023-10-15", freq="D"),
                "PRECTOTCORR": 0.5,
                "T2M_MAX": 25.0,
                "T2M_MIN": 15.0,
            }
        )
        ndvi = pd.DataFrame(
            [
                {"date": "2023-07-01", "kept": True, "mean_ndvi": 0.50, "std_ndvi": 0.05, "clear_pct": 80.0},
                {"date": "2023-07-02", "kept": True, "mean_ndvi": 0.60, "std_ndvi": 0.05, "clear_pct": 80.0},
            ]
        )
        events = storyline.extract_season_events(weather, ndvi, 2023)
        event_types = [event["type"] for event in events]
        self.assertNotIn("heavy_rain", event_types)
        self.assertNotIn("heat_run", event_types)
        # 184-day dry spell qualifies.
        self.assertIn("dry_spell", event_types)
        # NDVI change 0.10 is below the 0.15 event threshold.
        self.assertNotIn("ndvi_change", event_types)



class RunnerTests(unittest.TestCase):
    def test_coverage_counts_gaps_and_kept_scenes(self):
        days = pd.date_range("2023-04-15", "2023-10-15")
        weather = pd.DataFrame({"date": days.delete([3, 4])})
        scenes = pd.DataFrame(
            {
                "date": ["2023-03-01", "2023-06-01", "2023-07-01"],
                "kept": [True, True, False],
            }
        )
        result = run_storyline.coverage(weather, scenes, 2023)
        self.assertEqual(result["season_days"], 184)
        self.assertEqual(result["missing_weather_days"], 2)
        self.assertEqual(result["ndvi_scenes_used"], 1)

    def test_find_field_dir_ignores_case_and_rejects_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            field = Path(tmp) / "growers/g1/farms/f1/fields/ia-r1"
            field.mkdir(parents=True)
            found = run_storyline.find_field_dir(Path(tmp), "g1", "IA-R1")
            self.assertEqual(found, field)
            with self.assertRaises(ValueError):
                run_storyline.find_field_dir(Path(tmp), "g1", "nope")



if __name__ == "__main__":
    unittest.main()
