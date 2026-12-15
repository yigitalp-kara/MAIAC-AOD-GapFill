import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
builder = importlib.import_module("revision.build_daily_features")


class NativeCandidateTests(unittest.TestCase):
    def test_fill_range_qa_and_equal_orbit_means(self):
        raw = np.array([[[100, -100, 7000, -28672, 300]], [[300, 100, 500, 600, 900]]])
        qa = np.ones(raw.shape, dtype=np.uint16)
        qa[0, 0, 0] = 1 | (2 << 13)  # Dust aerosol model is valid strict QA.
        qa[1, 0, 4] = 3  # Cloudy; never enter the target.
        attrs = {"_FillValue": -28672, "valid_range": [-100, 6000], "scale_factor": .001, "add_offset": 0}
        qa_attrs = {"_FillValue": 0, "valid_range": [1, 65535]}
        mean, counts = builder.native_daily_mean(raw, qa, attrs, qa_attrs)
        np.testing.assert_allclose(mean, [[.2, 0, .5, .6, .3]])
        np.testing.assert_array_equal(counts, [[2, 2, 1, 1, 1]])

    def test_native_mean_uses_sds_scale_offset_and_rejects_missing_metadata(self):
        raw = np.array([[[12]], [[16]]]); qa = np.ones(raw.shape, dtype="u2")
        attrs = {"_FillValue": -1, "valid_range": [0, 20], "scale_factor": .1, "add_offset": 2}
        mean, counts = builder.native_daily_mean(raw, qa, attrs, {"_FillValue": 0, "valid_range": [1, 65535]})
        np.testing.assert_allclose(mean, [[1.2]])
        with self.assertRaisesRegex(ValueError, "valid_range"):
            builder.native_daily_mean(raw, qa, attrs, {"_FillValue": 0})
        with self.assertRaisesRegex(ValueError, "truncated QA"):
            builder.native_daily_mean(raw, qa, attrs, {"_FillValue": 0, "valid_range": [0, 255]})

    def test_grid_means_each_native_pixel_once_not_each_orbit(self):
        # First native pixel has two orbits; second has one. The cell target
        # must be (.2+.8)/2=.5, not orbit-weighted (.2*2+.8)/3=.4.
        result = builder.grid_native_pixels(np.array([10.01, 10.02, 10.03]),
                                            np.array([-29.99, -29.98, -29.97]),
                                            np.array([.2, .8, np.nan]), np.array([2, 1, 0]))
        np.testing.assert_array_equal(result["indices"], [0])
        self.assertAlmostEqual(result["aod_sum"][0] / result["observed_count"][0], .5)
        self.assertAlmostEqual(result["observed_count"][0] / result["native_count"][0], 2 / 3)
        self.assertEqual(result["orbit_count"][0], 3)

    def test_domain_and_no_valid_orbits(self):
        valid, indices = builder.cell_indices(np.array([10, 50, 20, np.nan]), np.array([-30, 20, 70, 20]))
        np.testing.assert_array_equal(valid, [True, False, False, False])
        np.testing.assert_array_equal(indices, [0])
        raw = np.full((2, 1, 1), -28672); qa = np.ones(raw.shape, dtype="u2")
        mean, count = builder.native_daily_mean(raw, qa, {"_FillValue": -28672, "valid_range": [-100, 6000], "scale_factor": .001}, {"valid_range": [1, 65535], "_FillValue": 0})
        self.assertTrue(np.isnan(mean).all()); self.assertEqual(count.sum(), 0)

    def test_orbit_stamps_are_signed_hours_and_platform_is_explicit(self):
        hours, terra = builder.parse_orbit_times("20120792330T  20120801330A", "2012-03-20", 2)
        np.testing.assert_array_equal(hours, [-.5, 13.5])
        np.testing.assert_array_equal(terra, [True, False])
        with self.assertRaises(ValueError):
            builder.parse_orbit_times("20120801330A", "2012-03-20", 2)

    def test_orbit_time_uses_same_native_pixel_weights_as_target(self):
        result = builder.grid_native_pixels(np.array([10.01, 10.02]), np.array([-29.99, -29.98]),
                                            np.array([.2, .8]), np.array([2, 1]),
                                            np.array([11., 14.]), np.array([1, 0]))
        self.assertEqual(result["hour_sum"][0] / result["observed_count"][0], 12.5)
        self.assertAlmostEqual(result["terra_orbit_count"][0] / result["orbit_count"][0], 1 / 3)


class NoonAndIdentityTests(unittest.TestCase):
    def test_forecast_reference_06_plus_six_is_selected_by_valid_noon(self):
        reference = np.array(["2012-03-20T06:00:00"], dtype="datetime64[ns]")
        ds = xr.Dataset({"aod550": (("time", "latitude", "longitude"), np.full((1, 2, 2), .3))},
                         coords={"time": reference, "latitude": [10, 11], "longitude": [-30, -29],
                                 "valid_time": ("time", reference + np.timedelta64(6, "h")), "step": np.timedelta64(6, "h")})
        with patch.object(builder, "LAT", np.array([10.25, 10.75])), patch.object(builder, "LON", np.array([-29.75, -29.25])), patch.object(builder, "SHAPE", (2, 2)):
            fields, times = builder.extract_grib_day([ds], "2012-03-20", ["aod550"])
            np.testing.assert_allclose(fields["aod550"], .3)
            self.assertEqual(times["aod550"]["valid_time_utc"], "2012-03-20T12:00:00Z")
            with self.assertRaises(KeyError):
                builder.extract_grib_day([ds], "2012-03-21", ["aod550"])

    def test_source_identity_detects_changed_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.write_bytes(b"first"); first = builder.file_identity(source)
            source.write_bytes(b"other"); second = builder.file_identity(source)
            self.assertNotEqual(first["sha256"], second["sha256"])
            self.assertNotEqual(builder.identity_hash(first), builder.identity_hash(second))

    def test_atomic_netcdf_and_identity_validation(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(builder, "LAT", np.array([10.025, 10.075])), patch.object(builder, "LON", np.array([-29.975, -29.925])), patch.object(builder, "SHAPE", (2, 2)):
            path = Path(directory) / "day.nc"
            fields = {k: np.full(4, .2, dtype="f4") for k in builder.get_feature_lists()["all_derived"] if k not in ("lat", "lon")}
            fields.update({"maiac_aod": np.full(4, .3, dtype="f4"), "legacy_maiac_aod": np.full(4, .4, dtype="f4"), "c_obs": np.full(4, .5, dtype="f4"), "observation_count": np.ones(4, dtype="u4"), "missing_mask": np.zeros(4, dtype="u1")})
            # Small test grids need chunk sizes bounded by their dimensions.
            builder.write_daily(path, fields, "2012-03-20", "source-hash")
            builder.validate_daily(path, "2012-03-20", "source-hash")
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                builder.validate_daily(path, "2012-03-20", "different-source")
            self.assertFalse(list(Path(directory).glob("*.partial")))
            before = builder.sha256_file(path)
            bad = dict(fields); bad["c_obs"] = np.full(4, 2., dtype="f4")
            with self.assertRaisesRegex(ValueError, "coverage"):
                builder.write_daily(path, bad, "2012-03-20", "source-hash")
            self.assertEqual(builder.sha256_file(path), before)

    def test_dates_are_explicit_normalized_and_unique(self):
        self.assertEqual(builder.parse_dates(["2012-03-21,2012-03-20", "2012-03-20"]), ["2012-03-20", "2012-03-21"])
        with self.assertRaises(ValueError):
            builder.parse_dates([])


if __name__ == "__main__":
    unittest.main()
