"""Tests for real orbit timing, physical neighbourhoods and sample accounting."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.revision.native_collocation import (
    Settings, crop_indices, grid_indices, merged_orbit_groups, metrics,
    overpass_values, parse_orbit_timestamps, run, scaled_sds, strict_qa,
    window_reference,
)


class FakeSDS:
    def get(self, **kwargs):
        return np.array([-28672, -100, 100, 6001], dtype=np.int16)

    def attributes(self):
        return {"_FillValue": -28672, "scale_factor": 0.001,
                "add_offset": 10, "valid_range": [-100, 6000]}


class NativeCollocationTests(unittest.TestCase):
    def test_metadata_times_and_platforms_are_parsed_in_orbit_order(self):
        values = parse_orbit_timestamps("20121091015T  20121091200A ", 2)
        self.assertEqual(values[0][0], pd.Timestamp("2012-04-18T10:15:00Z"))
        self.assertEqual(values[1][1], "Aqua")
        with self.assertRaisesRegex(ValueError, "no fixed-UTC fallback"):
            parse_orbit_timestamps(None, 2)
        with self.assertRaisesRegex(ValueError, "entries"):
            parse_orbit_timestamps("20121091015T", 2)
        with self.assertRaises(ValueError):
            parse_orbit_timestamps("20123671015T", 1)

    def test_aeronet_window_crosses_midnight_and_enforces_minimum(self):
        observations = pd.DataFrame({
            "datetime_utc": pd.to_datetime(["2012-04-17T23:50Z", "2012-04-18T00:20Z", "2012-04-18T00:31Z"]),
            "aeronet_aod550": [0.1, 0.3, 9.0]})
        ref = window_reference(observations, pd.Timestamp("2012-04-18T00:00Z"), 30, 2)
        self.assertEqual(ref["aeronet_n"], 2)
        self.assertAlmostEqual(ref["aeronet_aod550"], 0.2)
        ref = window_reference(observations, pd.Timestamp("2012-04-18T00:00Z"), 5, 2)
        self.assertEqual(ref["aeronet_n"], 0)
        self.assertTrue(np.isnan(ref["aeronet_aod550"]))

    def test_grouping_does_not_chain_timestamps_or_merge_platforms(self):
        parts = [{"time": pd.Timestamp("2012-04-18T10:00Z") + pd.Timedelta(minutes=m),
                  "platform": p} for m, p in [(0, "Terra"), (8, "Terra"), (16, "Terra"), (0, "Aqua")]]
        groups = merged_orbit_groups(parts, 10)
        self.assertEqual(sorted(map(len, groups)), [1, 1, 2])
        self.assertTrue(all(len({p["platform"] for p in g}) == 1 for g in groups))

    def test_scaled_native_range_retains_valid_negative_and_offset(self):
        scaled, valid = scaled_sds(FakeSDS())
        self.assertTrue(np.isnan(scaled[0]))
        self.assertAlmostEqual(float(scaled[1]), -0.11, places=6)
        self.assertEqual(valid.tolist(), [False, True, True, False])

    def test_qa_preserves_dust_and_smoke_bits_but_rejects_cloud_and_glint(self):
        qa = np.array([1, 1 | (1 << 13), 1 | (2 << 13), 3, 1 | (1 << 12)], dtype=np.uint16)
        self.assertEqual(strict_qa(qa).tolist(), [True, True, True, False, False])

    def test_crop_uses_native_pixel_centres_and_rejects_distant_tile(self):
        self.assertEqual(crop_indices((0, 100, 100, 0), (100, 100), (45, 55, 45, 55)), (43, 57, 43, 57))
        self.assertIsNone(crop_indices((0, 100, 100, 0), (100, 100), (101, 120, 10, 20)))

    def test_native_radius_grid_means_and_weights_are_distinct(self):
        lat, lon = 30.025, 10.025
        gi, gj = grid_indices(lat, lon, 0.05)
        pixels = pd.DataFrame({"pixel_id": ["a", "b", "c", "d"], "aod": [0.1, 0.5, 0.9, 9.0],
                               "legacy_confidence": [0.9, 0.1, 0.5, 0.5],
                               "distance_km": [1, 2, 3, 26], "grid_i": [gi, gi, gi + 1, gi + 100],
                               "grid_j": [gj, gj, gj, gj]})
        values = overpass_values(pixels, lat, lon, Settings(min_native_pixels=3))
        self.assertEqual(values["native_pixels"], 3)
        self.assertAlmostEqual(values["native_aod550"], 0.5)
        self.assertAlmostEqual(values["single_cell_equal_aod550"], 0.3)
        self.assertAlmostEqual(values["single_cell_legacy_weighted_aod550"], 0.14)
        self.assertAlmostEqual(values["grid_neighbourhood_equal_aod550"], 0.6)
        failed = overpass_values(pixels, lat, lon, Settings(min_native_pixels=5))
        self.assertTrue(np.isnan(failed["native_aod550"]))

    def test_common_metrics_do_not_hide_missing_estimator_and_empty_offset_bin(self):
        frame = pd.DataFrame({"accepted": [True, True], "offset_bin": ["<1h", "1-3h"],
                              "date": ["2012-04-18"] * 2, "AERONET_Site": ["A", "B"],
                              "aeronet_aod550": [0.1, 0.2], "native": [0.2, 0.4], "grid": [0.1, np.nan]})
        result = metrics(frame, ["native", "grid"], accepted_only=True)
        common = result[(result.offset_bin == "all") & (result.sample_rule == "common_finite")]
        self.assertTrue((common.n == 1).all())
        empty = result[result.offset_bin == ">3h"]
        self.assertTrue((empty.n == 0).all())
        self.assertTrue(empty.rmse.isna().all())
        self.assertTrue((metrics(pd.DataFrame(), ["native"]).n == 0).all())

    def test_held_out_year_rejected_before_opening_raw_data(self):
        with self.assertRaisesRegex(ValueError, "outside the protocol development"):
            run(["2023-04-18"], Settings(), maiac_dir="/does/not/exist", aeronet_dir="/does/not/exist")


if __name__ == "__main__":
    unittest.main()
