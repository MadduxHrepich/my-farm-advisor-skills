"""Unit tests for grower dashboard metrics and storyline events.

Run from the repository root with the runtime virtualenv, for example:

    /home/coder/my-farm-advisor-runtime/data-pipeline/.venv/bin/python -m unittest \
      discover -s my-farm-advisor/eda/grower-dashboard/src/tests -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_html  # noqa: E402
import load  # noqa: E402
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

    def test_season_totals_and_dry_spell(self):
        weather = self.weather.copy()
        weather.loc[weather["date"] == "2023-06-01", "PRECTOTCORR"] = 30.0
        weather.loc[weather["date"] == "2023-06-02", "PRECTOTCORR"] = 1.0
        weather.loc[weather["date"] == "2023-06-03", "PRECTOTCORR"] = 26.0
        result = metrics.weather_season_metrics(weather, 2023)
        self.assertAlmostEqual(result["season_rain_mm"], 57.0)
        # Tmax=32 capped at 32 (<30 cap? 32 > 30 -> 30), Tmin=10 floor -> mean 20 - 10 = 10
        self.assertAlmostEqual(result["gdd_c"], 1530.0)
        self.assertEqual(result["heat_days_32c"], 153)
        self.assertEqual(result["heavy_rain_days_25mm"], 2)
        self.assertEqual(result["season_observed_days"], 153)
        # Dry days: May 1-31 (31) and Jun 4-Sep 30 (119).
        self.assertEqual(result["longest_dry_spell_days"], 119)

    def test_season_boundaries_are_inclusive(self):
        weather = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2023-04-30", "2023-05-01", "2023-09-30", "2023-10-01"]
                ),
                "T2M_MAX": [25.0, 25.0, 25.0, 25.0],
                "T2M_MIN": [15.0, 15.0, 15.0, 15.0],
                "PRECTOTCORR": [100.0, 2.0, 3.0, 100.0],
            }
        )
        result = metrics.weather_season_metrics(weather, 2023)
        self.assertAlmostEqual(result["season_rain_mm"], 5.0)
        self.assertEqual(result["season_observed_days"], 2)

    def test_missing_weather_is_none_not_zero(self):
        weather = self.weather.copy()
        weather["PRECTOTCORR"] = np.nan
        weather["T2M_MAX"] = np.nan
        weather["T2M_MIN"] = np.nan
        result = metrics.weather_season_metrics(weather, 2023)
        self.assertIsNone(result["season_rain_mm"])
        self.assertIsNone(result["gdd_c"])
        self.assertIsNone(result["heat_days_32c"])
        self.assertIsNone(result["heavy_rain_days_25mm"])
        self.assertIsNone(result["longest_dry_spell_days"])
        empty = metrics.weather_season_metrics(pd.DataFrame(), 2023)
        self.assertIsNone(empty["season_rain_mm"])

    def test_sentinel_missing_conversion(self):
        frame = pd.DataFrame({"date": ["2023-05-01"], "T2M_MAX": [-999.0], "T2M_MIN": [-5.0]})
        cleaned = metrics.clean_missing_values(frame)
        self.assertTrue(pd.isna(cleaned.loc[0, "T2M_MAX"]))
        self.assertEqual(cleaned.loc[0, "T2M_MIN"], -5.0)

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

    def test_peak_ndvi_window_and_kept_filter(self):
        scenes = pd.DataFrame(
            [
                {"date": "2023-05-15", "year": 2023, "kept": True, "mean_ndvi": 0.90, "std_ndvi": 0.10, "clear_pct": 80.0},
                {"date": "2023-06-01", "year": 2023, "kept": True, "mean_ndvi": 0.70, "std_ndvi": 0.11, "clear_pct": 75.0},
                {"date": "2023-07-01", "year": 2023, "kept": False, "mean_ndvi": 0.99, "std_ndvi": 0.12, "clear_pct": 40.0},
                {"date": "2023-08-01", "year": 2023, "kept": True, "mean_ndvi": 0.80, "std_ndvi": 0.13, "clear_pct": 82.0},
                {"date": "2023-09-16", "year": 2023, "kept": True, "mean_ndvi": 0.95, "std_ndvi": 0.14, "clear_pct": 85.0},
            ]
        )
        peak = metrics.peak_ndvi_from_scenes(scenes, 2023)
        self.assertAlmostEqual(peak["peak_ndvi"], 0.80)
        self.assertEqual(peak["peak_date"], "2023-08-01")
        self.assertAlmostEqual(peak["peak_ndvi_sd"], 0.13)
        self.assertEqual(peak["peak_scene_count"], 2)

    def test_peak_absent_is_none(self):
        empty = metrics.peak_ndvi_from_scenes(pd.DataFrame(), 2023)
        self.assertIsNone(empty["peak_ndvi"])
        self.assertEqual(empty["peak_scene_count"], 0)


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


class SoilScoreTests(unittest.TestCase):
    def test_part_formulas(self):
        self.assertAlmostEqual(metrics.organic_matter_part(1.0), 0.0)
        self.assertAlmostEqual(metrics.organic_matter_part(2.5), 15.0)
        self.assertAlmostEqual(metrics.organic_matter_part(4.0), 30.0)
        self.assertAlmostEqual(metrics.organic_matter_part(5.0), 30.0)  # clipped
        self.assertAlmostEqual(metrics.ph_part(6.0), 25.0)
        self.assertAlmostEqual(metrics.ph_part(7.0), 25.0)
        self.assertAlmostEqual(metrics.ph_part(5.5), 12.5)
        self.assertAlmostEqual(metrics.ph_part(5.0), 0.0)
        self.assertAlmostEqual(metrics.ph_part(7.5), 12.5)
        self.assertAlmostEqual(metrics.ph_part(8.0), 0.0)
        self.assertAlmostEqual(metrics.ph_part(4.5), 0.0)
        self.assertAlmostEqual(metrics.awc_part(0.10), 0.0)
        self.assertAlmostEqual(metrics.awc_part(0.15), 12.5)
        self.assertAlmostEqual(metrics.awc_part(0.20), 25.0)
        self.assertAlmostEqual(metrics.awc_part(0.30), 25.0)
        self.assertAlmostEqual(metrics.drainage_factor("Well"), 1.0)
        self.assertAlmostEqual(metrics.drainage_factor("Well drained"), 1.0)
        self.assertAlmostEqual(metrics.drainage_factor("Moderately well"), 0.9)
        self.assertAlmostEqual(metrics.drainage_factor("Somewhat poorly"), 0.7)
        self.assertAlmostEqual(metrics.drainage_factor("Poorly"), 0.5)
        self.assertAlmostEqual(metrics.drainage_factor("Very poorly"), 0.3)
        self.assertAlmostEqual(metrics.drainage_factor("Excessively drained"), 0.4)
        self.assertIsNone(metrics.organic_matter_part(None))

    def test_depth_component_and_area_weighting(self):
        rows = pd.DataFrame(
            [
                # Map unit 1, component A (60%): horizons 0-15 and 15-30.
                {"mukey": "1", "compname": "A", "comppct_r": 60, "drainagecl": "Well", "hzdept_r": 0, "hzdepb_r": 15, "om_r": 2.0, "ph1to1h2o_r": 6.5, "awc_r": 0.15},
                {"mukey": "1", "compname": "A", "comppct_r": 60, "drainagecl": "Well", "hzdept_r": 15, "hzdepb_r": 30, "om_r": 4.0, "ph1to1h2o_r": 7.5, "awc_r": 0.20},
                # Below 30 cm: must not affect the top-30 cm score.
                {"mukey": "1", "compname": "A", "comppct_r": 60, "drainagecl": "Well", "hzdept_r": 30, "hzdepb_r": 60, "om_r": 100.0, "ph1to1h2o_r": 1.0, "awc_r": 1.0},
                # Map unit 1, component B (40%).
                {"mukey": "1", "compname": "B", "comppct_r": 40, "drainagecl": "Poorly", "hzdept_r": 0, "hzdepb_r": 30, "om_r": 1.0, "ph1to1h2o_r": 5.0, "awc_r": 0.10},
                # Map unit 2, component C (100%).
                {"mukey": "2", "compname": "C", "comppct_r": 100, "drainagecl": "Somewhat poorly", "hzdept_r": 0, "hzdepb_r": 30, "om_r": 4.0, "ph1to1h2o_r": 8.0, "awc_r": 0.20},
                # Map unit not present in the field polygon areas: ignored.
                {"mukey": "3", "compname": "D", "comppct_r": 100, "drainagecl": "Well", "hzdept_r": 0, "hzdepb_r": 30, "om_r": 10.0, "ph1to1h2o_r": 7.0, "awc_r": 0.9},
            ]
        )
        result = metrics.compute_soil_score(rows, {"1": 300.0, "2": 100.0})
        # Weighted raw means: OM 2.65%, pH 6.65, AWC 0.15875, drainage factor 0.775
        self.assertAlmostEqual(result["soil_om_pct"], 2.65)
        self.assertAlmostEqual(result["soil_ph"], 6.65)
        self.assertAlmostEqual(result["soil_awc"], 0.15875)
        self.assertAlmostEqual(result["soil_drainage_factor"], 0.775)
        self.assertAlmostEqual(result["soil_om_part"], 16.5)
        self.assertAlmostEqual(result["soil_ph_part"], 25.0)
        self.assertAlmostEqual(result["soil_awc_part"], 14.6875)
        self.assertAlmostEqual(result["soil_drainage_part"], 15.5)
        self.assertAlmostEqual(result["soil_score"], 71.6875)
        self.assertTrue(result["has_soil_data"])

    def test_empty_soil_is_none_not_zero(self):
        result = metrics.compute_soil_score(pd.DataFrame(), {})
        self.assertFalse(result["has_soil_data"])
        self.assertIsNone(result["soil_score"])
        self.assertIsNone(result["soil_om_part"])
        partial = metrics.compute_soil_score([], {"1": 100.0})
        self.assertFalse(partial["has_soil_data"])
        self.assertIsNone(partial["soil_score"])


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


class PearsonTests(unittest.TestCase):
    def test_perfect_and_partial_correlation(self):
        self.assertAlmostEqual(metrics.pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0)
        self.assertAlmostEqual(metrics.pearson_r([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]), -1.0)
        r = metrics.pearson_r([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])
        self.assertIsNotNone(r)
        self.assertGreater(r, 0.5)
        self.assertLess(r, 1.0)

    def test_undefined_cases(self):
        self.assertIsNone(metrics.pearson_r([1.0], [2.0]))
        self.assertIsNone(metrics.pearson_r([1.0, 2.0], [5.0, 5.0]))
        self.assertIsNone(metrics.pearson_r([1.0, np.nan, 2.0], [2.0, 3.0, np.nan]))
        with self.assertRaises(ValueError):
            metrics.pearson_r([1.0, 2.0], [1.0])


class FieldInsightTests(unittest.TestCase):
    def setUp(self):
        self.drainage = {
            "f1": 10.0,
            "f2": 12.0,
            "f3": 14.0,
            "f4": 16.0,
            "f5": 18.0,
            "f6": 20.0,
            "f7": 22.0,
            "f8": 24.0,
            "f9": 26.0,
            "f10": 28.0,
        }
        self.variability = {
            "f1": 0.01,
            "f2": 0.02,
            "f3": 0.03,
            "f4": 0.09,
            "f5": 0.08,
            "f6": 0.07,
            "f7": 0.02,
            "f8": 0.03,
            "f9": 0.04,
            "f10": 0.05,
        }
        self.ndvi = {
            "f1": 0.70,
            "f2": 0.71,
            "f3": 0.72,
            "f4": 0.80,
            "f5": 0.81,
            "f6": 0.82,
            "f7": 0.95,
            "f8": 0.93,
            "f9": 0.60,
            "f10": 0.61,
        }

    def test_action_rules_and_precedence(self):
        choose = build_html.choose_field_action
        for field_id in ("f1", "f2", "f3"):
            self.assertEqual(
                choose(field_id, self.drainage, self.variability, self.ndvi)["code"],
                "drainage",
            )
        for field_id in ("f4", "f5", "f6"):
            self.assertEqual(
                choose(field_id, self.drainage, self.variability, self.ndvi)["code"],
                "variability",
            )
        for field_id in ("f9", "f10"):
            self.assertEqual(
                choose(field_id, self.drainage, self.variability, self.ndvi)["code"],
                "ndvi",
            )
        for field_id in ("f7", "f8"):
            self.assertEqual(
                choose(field_id, self.drainage, self.variability, self.ndvi)["code"],
                "monitor",
            )
        self.assertEqual(
            choose("unknown", {}, {}, {})["code"],
            "monitor",
        )

    def test_field_insight_text_and_missing_states(self):
        summary_rows = [
            {
                "field_id": "ia-r1",
                "display_name": "ia-r1",
                "mean_peak_ndvi": 0.80,
                "mean_peak_ndvi_sd": 0.04,
                "soil_score": 85.0,
                "soil_om_part": 20.0,
                "soil_ph_part": 20.0,
                "soil_awc_part": 20.0,
                "soil_drainage_part": 12.0,
            },
            {
                "field_id": "ia-r2",
                "display_name": "ia-r2",
                "mean_peak_ndvi": 0.90,
                "mean_peak_ndvi_sd": 0.06,
                "soil_score": 90.0,
                "soil_om_part": 24.0,
                "soil_ph_part": 22.0,
                "soil_awc_part": 20.0,
                "soil_drainage_part": 16.0,
            },
            {
                "field_id": "ia-r3",
                "display_name": "ia-r3",
                "mean_peak_ndvi": None,
                "mean_peak_ndvi_sd": None,
                "soil_score": None,
                "soil_om_part": None,
                "soil_ph_part": None,
                "soil_awc_part": None,
                "soil_drainage_part": None,
            },
        ]
        field_year = pd.DataFrame(
            [
                {
                    "field_id": "ia-r1",
                    "year": 2022,
                    "crop_name": "Corn",
                    "season_rain_mm": 500.0,
                    "peak_ndvi": 0.85,
                },
                {
                    "field_id": "ia-r1",
                    "year": 2023,
                    "crop_name": "Corn",
                    "season_rain_mm": 300.0,
                    "peak_ndvi": 0.70,
                },
                {
                    "field_id": "ia-r2",
                    "year": 2023,
                    "crop_name": "Soybeans",
                    "season_rain_mm": 320.0,
                    "peak_ndvi": 0.92,
                },
            ]
        )
        loaded = load.LoadedGrower(
            grower_slug="test-grower",
            grower_name="Test Grower",
            pipeline_dir=Path("/tmp/data-pipeline"),
            grower_dir=Path("/tmp/data-pipeline/growers/test-grower"),
            years=[2022, 2023],
            latest_year=2023,
            fields=[],
            field_summary=pd.DataFrame(summary_rows),
            field_year=field_year,
            scenes=pd.DataFrame(),
        )
        insights = build_html.build_field_insights(loaded)
        first = insights["ia-r1"]
        self.assertIn("ranks 2 of 2 fields with data (0.800)", first["headline"])
        facts = {item["label"]: item["text"] for item in first["facts"]}
        self.assertEqual(
            facts["Lowest year"],
            "2023: Corn, 0.700 peak NDVI, 300.0 mm rain.",
        )
        self.assertEqual(
            facts["Weakest soil part"],
            "Drainage: 12.0 of 20 points (60%).",
        )
        self.assertIn("Ranks 2 of 2 fields", facts["Variability rank"])
        self.assertEqual(
            first["actions"],
            [
                "Check tile drainage and wet spots.",
                "Zone-sample to check within-field variability.",
            ],
        )

        missing = insights["ia-r3"]
        self.assertEqual(
            missing["headline"], "No satellite data for a mean peak NDVI rank."
        )
        missing_facts = {item["label"]: item["text"] for item in missing["facts"]}
        self.assertEqual(missing_facts["Lowest year"], "No satellite data.")
        self.assertEqual(missing_facts["Weakest soil part"], "No soil data.")
        self.assertEqual(missing_facts["Variability rank"], "No satellite data.")
        self.assertEqual(
            missing["actions"], ["Keep the current plan and monitor."]
        )


class FindingTests(unittest.TestCase):
    def _loaded_grower(self, years: list[int]) -> load.LoadedGrower:
        ndvi_by_year = {2021: 0.80, 2022: 0.90, 2023: 0.70}
        rain_by_year = {2021: 400.0, 2022: 600.0, 2023: 300.0}
        field_year = pd.DataFrame(
            [
                {
                    "field_id": "ia-r1",
                    "year": year,
                    "crop_name": "Corn",
                    "season_rain_mm": rain_by_year[year],
                    "heat_days_32c": 5.0,
                    "peak_ndvi": ndvi_by_year[year],
                }
                for year in years
            ]
        )
        field_summary = pd.DataFrame(
            [
                {
                    "field_id": "ia-r1",
                    "area_acres": 100.0,
                    "mean_peak_ndvi": 0.80,
                    "mean_peak_ndvi_sd": 0.05,
                    "mean_season_rain": 433.3,
                    "weather_present": True,
                    "soil_score": 85.0,
                    "soil_om_part": 20.0,
                    "soil_ph_part": 20.0,
                    "soil_awc_part": 20.0,
                    "soil_drainage_part": 12.0,
                }
            ]
        )
        return load.LoadedGrower(
            grower_slug="test-grower",
            grower_name="Test Grower",
            pipeline_dir=Path("/tmp/data-pipeline"),
            grower_dir=Path("/tmp/data-pipeline/growers/test-grower"),
            years=years,
            latest_year=max(years),
            fields=[],
            field_summary=field_summary,
            field_year=field_year,
            scenes=pd.DataFrame(),
        )

    def test_rain_and_crop_greenness_finding(self):
        findings, _ = build_html.build_findings_and_actions(
            self._loaded_grower([2021, 2022, 2023])
        )
        greenness = [f for f in findings if f["lead"] == "Rain and crop greenness"]
        self.assertEqual(len(greenness), 1)
        text = greenness[0]["text"]
        self.assertIn("2023 had the lowest yearly mean peak NDVI", text)
        self.assertIn("(0.700)", text)
        self.assertIn("ranked the driest of 3 seasons", text)
        self.assertIn("2022 had the highest (0.900)", text)
        self.assertIn("ranked the wettest of 3 seasons", text)
        self.assertIn(
            "This is a pattern in 3 seasons, not proof that rain was the reason.",
            text,
        )

    def test_rain_and_crop_greenness_omitted_with_fewer_than_three_years(self):
        findings, _ = build_html.build_findings_and_actions(
            self._loaded_grower([2021, 2022])
        )
        leads = [f["lead"] for f in findings]
        self.assertNotIn("Rain and crop greenness", leads)


class JsonSafetyTests(unittest.TestCase):
    def test_closing_script_escaped(self):
        text = build_html.safe_json_dumps(
            {"label": "</script><script>alert(1)</script>", "bad": float("nan"), "numpy": np.int64(3)}
        )
        self.assertNotIn("</script>", text)
        self.assertIn("<\\/script>", text)
        decoded = json.loads(text)
        self.assertEqual(decoded["label"], "</script><script>alert(1)</script>")
        self.assertIsNone(decoded["bad"])
        self.assertEqual(decoded["numpy"], 3)


if __name__ == "__main__":
    unittest.main()
